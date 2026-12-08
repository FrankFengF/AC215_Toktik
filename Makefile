#   make pipeline          full data pipeline  -> data/{raw,processed,scorer}/v1/
#   make pipeline-sample   500-row smoke test  -> data/{raw,processed,scorer}/sample/
#   make upload           copy data/<stage>/<version>/ to gs://$GCS_BUCKET/ (for STORAGE_MODE=gcs)
#   make scorer-permutation  leakage check for the deployed scorer -> data/scorer/v1/permutation.json
#   make scorer-reward-probe what the scorer may be used for      -> data/scorer/v1/reward_probe.json
#   make briefs            M2.7 brief_builder with Gemini (COSTS MONEY) -> data/briefs/v1/
#   make briefs-mock       same stage, no API and no credentials
#   make prefs             M2.8 preference_builder: briefs/v1 -> prefs/v1 (SFT rows, DPO pairs)
#   make app               api_service (:9000) + frontend (:3000), open http://localhost:3000
#   make down              stop the app
#   make run               pipeline-sample, then app scored by scorer/sample/
#   make local-model       pull the Ollama model for MODEL_MODE=local (runs on the host)
#   make test / make lint
#   make coverage          tests plus line coverage of preprocess, scorer and api_service
#   make system-test       M4.6: train a scorer on synthetic data, start the app, run tests/system
#   make vertex-pipeline  M3.6 Vertex AI pipeline: preprocess -> train scorer -> gate (README)
#   make vertex-pipeline-sample  same on 500 rows, a few minutes
#   make model-server      build the model_server image (serving.model baked in) and run it on :8080
#   make push-model / push-api / push-web   build for linux/amd64 and push (model, api: dev VM)
#   make deploy-setup      one-time service accounts + IAM bindings (needs run.admin)
#   make cd-setup          one-time: GitHub Actions deploy account, keyless login (M5 CD)
#   make deploy            deploy scriptcue-model (private), scriptcue-api and scriptcue-web (public)
#   make test-deployed     smoke tests against the deployed services
#   make monitoring-setup  log-based metrics + Cloud Monitoring dashboard (docs/monitoring.md)

# Recorded in every manifest.json.
export GIT_COMMIT := $(shell git rev-parse --short HEAD)

# Own "sample" version so it never overwrites v1; local only.
SAMPLE_ENV := -e SAMPLE_N=500 -e DATA_VERSION=sample -e STORAGE_MODE=local

.PHONY: pipeline pipeline-sample upload scorer-permutation scorer-reward-probe briefs briefs-mock prefs app down run local-model model-files test lint system-up system-test vertex-pipeline vertex-pipeline-sample model-server-image model-server push-model push-api push-web deploy-setup cd-setup deploy-model deploy-api deploy-web deploy test-deployed monitoring-setup

.env:
	cp .env.example .env

# Writes where .env says; set STORAGE_MODE=gcs in .env to write to the bucket (VM only for now).
pipeline: .env
	docker compose build
	docker compose run --rm data_ingestion
	docker compose run --rm preprocess
	docker compose run --rm scorer

pipeline-sample: .env
	docker compose build
	docker compose run --rm $(SAMPLE_ENV) data_ingestion
	docker compose run --rm $(SAMPLE_ENV) preprocess
	docker compose run --rm $(SAMPLE_ENV) scorer

# Containers in STORAGE_MODE=gcs read gs://$GCS_BUCKET/<stage>/<version>/. DVC's copy
# (gs://.../dvc/) is content-addressed and cannot be read by path, so upload the
# versioned directories themselves. rsync never deletes anything in the bucket.
UPLOAD_VERSIONS ?= v1 sample
GCS_BUCKET ?= $(shell sed -n 's/^GCS_BUCKET=//p' .env 2>/dev/null)

upload: .env
	@test -n "$(GCS_BUCKET)" || { echo "GCS_BUCKET is empty in .env"; exit 1; }
	@for v in $(UPLOAD_VERSIONS); do for d in data/*/$$v; do \
		[ -d "$$d" ] || continue; \
		echo "$$d -> gs://$(GCS_BUCKET)/$${d#data/}"; \
		gcloud storage rsync --recursive "$$d" "gs://$(GCS_BUCKET)/$${d#data/}" || exit 1; \
	done; done

# Refits the deployed scorer config on shuffled training labels (scorer.permutation_n,
# ~4 min). Run after `make pipeline`; not part of it.
scorer-permutation: .env
	docker compose build scorer
	docker compose run --rm --entrypoint "uv run --frozen --no-dev python scorer/permutation_test.py" scorer

# Measures what the deployed scorer may be used for: gameability by CTA wording (is it
# safe as an optimisation target?), per-metric re-ranking (is it useful as a ranker?),
# and within-creator label spread (which metrics can supply DPO pairs). Seconds, no training.
scorer-reward-probe: .env
	docker compose build scorer
	docker compose run --rm --entrypoint "uv run --frozen --no-dev python scorer/reward_probe.py" scorer

# M2.7 brief_builder. Deliberately NOT part of `make pipeline`: one Gemini call per
# video, ~2,600 of them, so it costs money and takes tens of minutes. The run is
# resumable -- re-running skips the video_ids already written. Needs ADC
# (`gcloud auth application-default login`) and GEMINI_MODEL in .env.
briefs: .env
	docker compose build brief_builder
	BRIEF_BUILDER_MODE=gemini docker compose run --rm brief_builder $(ARGS)

# Same stage end to end with the deterministic generator: no API, no credentials,
# no cost. This is what CI and a smoke test run.
briefs-mock: .env
	docker compose build brief_builder
	BRIEF_BUILDER_MODE=mock docker compose run --rm brief_builder

# M2.8 preference_builder: briefs/<preference_builder.briefs_version> -> prefs/<PREFS_VERSION, v1>
# (SFT rows, arm-A DPO pairs, arm-B chosen rows, eval briefs). No API and no cost. Reads and
# writes where .env says. Refuses a mock briefs run: with STORAGE_MODE=local, run
# `uv run dvc pull data/briefs/v1.dvc` first.
prefs: .env
	docker compose build preference_builder
	docker compose run --rm preference_builder

# Scores variants with data/scorer/<SCORER_VERSION, default DATA_VERSION>/model.joblib
# if it exists (make pipeline).
# Name the services: a bare `up` would also start the pipeline stages.
app: .env
	docker compose --profile app up --build api_service frontend

down:
	docker compose --profile app down

# pipeline-sample trains scorer/sample/, not v1, so the app has to load that model.
run: pipeline-sample
	SCORER_VERSION=sample $(MAKE) app

# MODEL_MODE=local generates with an LLM served by Ollama on this machine (not in Docker:
# containers on a Mac cannot use the GPU). OLLAMA_MODEL comes from .env, default serving.model.
# The SFT model is created from its GGUF (make model-files); any other tag is pulled.
OLLAMA_MODEL ?= $(or $(shell sed -n 's/^OLLAMA_MODEL=//p' .env 2>/dev/null),$(call serving,model))

local-model: .env model-files
	@command -v ollama >/dev/null || { echo "Install Ollama first: https://ollama.com/download"; exit 1; }
	@if [ "$(OLLAMA_MODEL)" = "$(call serving,model)" ] && [ -f $(MODEL_FILES)/Modelfile ]; then \
		cd $(MODEL_FILES) && ollama create $(OLLAMA_MODEL) -f Modelfile; \
	else ollama pull $(OLLAMA_MODEL); fi

test:
	uv run pytest -q

# ---- M4.6 system tests: the app as it runs, end to end (tests/system/README.md) ----
# The real preprocess and scorer containers train scorer/ci/ on a synthetic raw table (no
# dataset download, no credentials); the app then starts with that scorer and tests/system/
# drives it over HTTP and in a headless browser. Needs MODEL_MODE=mock in .env (the default).
# CI (.github/workflows/system.yml) runs exactly this target.
SYSTEM_VERSION := ci
SYSTEM_ENV := -e DATA_VERSION=$(SYSTEM_VERSION) -e STORAGE_MODE=local -e WANDB_MODE=disabled
# SYSTEM_BUILD=0 uses the preprocess, scorer, api_service and frontend images already there and
# builds nothing. CI builds them in an earlier step with its layer cache (docker buildx bake in
# system.yml), then runs `make system-test SYSTEM_BUILD=0`.
SYSTEM_BUILD ?= 1
system_build = $(filter 1,$(SYSTEM_BUILD))

system-up: .env
	uv run python tests/system/make_raw.py $(SYSTEM_VERSION)
	$(if $(system_build),docker compose build preprocess scorer)
	docker compose run --rm $(SYSTEM_ENV) preprocess
	docker compose run --rm $(SYSTEM_ENV) scorer --no-bootstrap --no-wandb
	SCORER_VERSION=$(SYSTEM_VERSION) docker compose --profile app up -d $(if $(system_build),--build,--no-build) api_service frontend
	@echo "waiting for the API to load scorer/$(SYSTEM_VERSION) ..."
	@for i in $$(seq 1 90); do \
		curl -sf http://localhost:9000/health | grep -q '"scorer":"$(SYSTEM_VERSION)"' && exit 0; \
		sleep 2; \
	done; echo "API not ready:"; curl -s http://localhost:9000/health; exit 1

system-test: system-up
	SCRIPTCUE_SYSTEM_API_URL=http://localhost:9000 SCRIPTCUE_SYSTEM_WEB_URL=http://localhost:3000 \
		SCRIPTCUE_SYSTEM_SCORER=$(SYSTEM_VERSION) \
		uv run --with "playwright>=1.48" pytest -q -rs tests/system; \
		status=$$?; docker compose --profile app down; exit $$status

coverage:
	uv run pytest -q --cov=preprocess --cov=scorer --cov=api_service --cov-report=term-missing

lint:
	uv run ruff check .

# M3.6. Needs the preprocess and scorer images for this commit in Artifact Registry
# (README "Vertex AI pipeline") and `gcloud auth application-default login`.
vertex-pipeline:
	uv run --project src/workflow python src/workflow/pipeline.py run $(ARGS)

vertex-pipeline-sample:
	uv run --project src/workflow python src/workflow/pipeline.py run --sample $(ARGS)

# ---- M3.7-M3.8 serving on Cloud Run (docs/deploy.md) ------------------------
# Project, region and image registry come from .env; sizes and the model from the
# serving: section of config/pipeline.yaml. Deploys use your own gcloud login.
GCP_PROJECT ?= $(or $(shell sed -n 's/^GCP_PROJECT=//p' .env 2>/dev/null),scriptcue-ac215)
GCP_REGION ?= $(or $(shell sed -n 's/^GCP_REGION=//p' .env 2>/dev/null),us-central1)
REGISTRY := $(GCP_REGION)-docker.pkg.dev/$(GCP_PROJECT)/scriptcue
GCLOUD := gcloud --project=$(GCP_PROJECT)

# $(call serving,<key.path>) -> one value of the serving: section, e.g. model_server.cpu
serving = $(shell uv run --quiet python -c "import yaml; v = yaml.safe_load(open('config/pipeline.yaml'))['serving']; [v := v[k] for k in '$(1)'.split('.')]; print(v)")

# The model_server's weights: serving.model_gguf (our SFT export: GGUF + Modelfile) downloaded
# into build/model_server/, the image's `gguf` build context. Downloaded once per export folder
# (.source remembers which); left empty when model_gguf is null, so the image pulls the tag.
# Without gcloud's optional crc32c helper, the default hash check fails at the end and leaves
# a .gstmp file. One download stream (no sliced download, which needs crc32c) and
# if_fast_else_skip let gcloud check the GGUF against its md5 instead.
MODEL_FILES := build/model_server

model-files:
	@mkdir -p $(MODEL_FILES); src="$(call serving,model_gguf)"; \
	if [ "$$src" = "None" ]; then rm -rf $(MODEL_FILES)/*; \
		echo "serving.model_gguf is null: $(call serving,model) will be pulled from ollama.com"; \
	elif [ "$$(cat $(MODEL_FILES)/.source 2>/dev/null)" = "$$src" ]; then \
		echo "model files already in $(MODEL_FILES) ($$src)"; \
	else rm -rf $(MODEL_FILES)/* $(MODEL_FILES)/.source && \
		CLOUDSDK_STORAGE_SLICED_OBJECT_DOWNLOAD_MAX_COMPONENTS=1 \
		CLOUDSDK_STORAGE_CHECK_HASHES=if_fast_else_skip \
		gcloud storage cp "$$src/*" $(MODEL_FILES)/ && echo "$$src" > $(MODEL_FILES)/.source; fi

# Local build for this machine's architecture, then serve on http://localhost:8080.
model-server-image: model-files
	docker build -t scriptcue/model_server:latest --build-arg MODEL=$(call serving,model) \
		--build-context gguf=$(MODEL_FILES) src/model_server

model-server: model-server-image
	docker run --rm -p 8080:8080 -e OLLAMA_NUM_PARALLEL=$(call serving,n_candidates) scriptcue/model_server:latest

# ---- deploy to Cloud Run: push-* on an amd64 machine, then deploy-* with your own login ----
# Order the first time: push-model, deploy-model, deploy-setup, push-api, deploy-api, push-web,
# deploy-web (docs/deploy.md). Images are tagged with the commit, so every Cloud Run revision
# can be traced to its code.
# Not `?=`: the upload section above already set GCS_BUCKET, to "" when there is no .env,
# and `?=` would keep that empty value (a deploy from a fresh clone then gave the API
# GCS_BUCKET= and no scorer, 2026-11-28). A value on the command line still wins.
GCS_BUCKET := $(or $(GCS_BUCKET),scriptcue-ac215)
MODEL_IMAGE = $(REGISTRY)/model_server:$(GIT_COMMIT)
API_IMAGE = $(REGISTRY)/api_service:$(GIT_COMMIT)
WEB_IMAGE = $(REGISTRY)/frontend:$(GIT_COMMIT)
MODEL_SA = scriptcue-model@$(GCP_PROJECT).iam.gserviceaccount.com
API_SA = scriptcue-api@$(GCP_PROJECT).iam.gserviceaccount.com
WEB_SA = scriptcue-web@$(GCP_PROJECT).iam.gserviceaccount.com
# The model service's https URL, asked from Cloud Run when deploy-api runs (never hard-coded).
model_url = $(shell $(GCLOUD) run services describe scriptcue-model --region=$(GCP_REGION) --format='value(status.url)')
api_url = $(shell $(GCLOUD) run services describe scriptcue-api --region=$(GCP_REGION) --format='value(status.url)')
# Cloud Run gives every service two URLs: https://<service>-<project number>.<region>.run.app, and
# the older https://<service>-<hash>-<region code>.a.run.app (what `describe` returns), whose hash
# is the same for every service of a project and region. Both work; the browser may use either,
# so the API's CORS list allows the frontend on both, plus the local dev servers.
PROJECT_NUMBER = $(shell $(GCLOUD) projects describe $(GCP_PROJECT) --format='value(projectNumber)')
api_public_url = https://scriptcue-api-$(PROJECT_NUMBER).$(GCP_REGION).run.app
web_url = https://scriptcue-web-$(PROJECT_NUMBER).$(GCP_REGION).run.app
web_url_legacy = $(subst scriptcue-api,scriptcue-web,$(api_url))
web_origins = $(web_url),$(web_url_legacy),http://localhost:3000,http://localhost:5173
# With serving.model_server.gpu: 0 the model server runs on CPU: no GPU flags, and request-based
# billing (an idle instance costs nothing). With a GPU, Cloud Run requires instance-based billing.
gpu_flags = $(if $(filter 0,$(call serving,model_server.gpu)),,--gpu=$(call serving,model_server.gpu) \
	--gpu-type=$(call serving,model_server.gpu_type) --no-gpu-zonal-redundancy --no-cpu-throttling)

# Build for linux/amd64 and push to Artifact Registry. Run on the dev VM: native amd64 and a
# fast push (a Mac works too, emulating amd64, much slower for the torch layer of the API).
# A copy of the code without .git needs GIT_COMMIT=<sha>. Once per machine:
#   gcloud auth configure-docker $(GCP_REGION)-docker.pkg.dev
push-model: model-files
	docker build --platform=linux/amd64 -t $(MODEL_IMAGE) --build-arg MODEL=$(call serving,model) \
		--build-context gguf=$(MODEL_FILES) src/model_server
	docker push $(MODEL_IMAGE)

# Same image as `make app` plus config/pipeline.yaml baked in (Cloud Run has no config mount).
push-api:
	docker build --platform=linux/amd64 -f src/api_service/Dockerfile -t api_service-base:$(GIT_COMMIT) src
	docker build --platform=linux/amd64 -f src/with-config.Dockerfile \
		--build-arg BASE_IMAGE=api_service-base:$(GIT_COMMIT) -t $(API_IMAGE) config
	docker push $(API_IMAGE)

# The frontend calls the API from the browser, so the API's URL is baked into the bundle. Fast on
# a Mac too: the Node build stage runs natively, the nginx stage has nothing to run.
push-web:
	docker build --platform=linux/amd64 --build-arg VITE_API_URL=$(api_public_url) -t $(WEB_IMAGE) src/frontend
	docker push $(WEB_IMAGE)

# One-time IAM setup (needs roles/run.admin, which Frank granted Nate). Every link between the
# services is an explicit binding; least privilege (docs/ms3/serving_design.md section 6):
#   scriptcue-model: no roles at all (reads nothing from GCP)
#   scriptcue-api:   run.invoker on scriptcue-model only, objectViewer on the bucket (the scorer)
#   scriptcue-web:   no roles (nginx serving static files)
# "-" = carry on if the account already exists. Needs the scriptcue-model service to exist.
# Re-runnable: adding a binding that exists changes nothing.
deploy-setup:
	-$(GCLOUD) iam service-accounts create scriptcue-model --display-name="ScriptCue model server (no roles)"
	-$(GCLOUD) iam service-accounts create scriptcue-api --display-name="ScriptCue public API"
	-$(GCLOUD) iam service-accounts create scriptcue-web --display-name="ScriptCue frontend (no roles)"
	$(GCLOUD) run services add-iam-policy-binding scriptcue-model --region=$(GCP_REGION) \
		--member=serviceAccount:$(API_SA) --role=roles/run.invoker
	gcloud storage buckets add-iam-policy-binding gs://$(GCS_BUCKET) --project=$(GCP_PROJECT) \
		--member=serviceAccount:$(API_SA) --role=roles/storage.objectViewer

# One-time setup of continuous deployment (.github/workflows/deploy.yml, docs/deploy.md): a
# github-deployer service account that GitHub Actions of this repository only can impersonate,
# keyless (Workload Identity Federation). Needs IAM admin on the project. Re-runnable.
#   artifactregistry.writer: push the images      storage.objectViewer: read the model GGUF
#   container.developer:     roll out to GKE (used once the GKE job is added)
GITHUB_REPO ?= FrankFengF/AC215_Toktik
DEPLOY_SA = github-deployer@$(GCP_PROJECT).iam.gserviceaccount.com
WIF_POOL = projects/$(PROJECT_NUMBER)/locations/global/workloadIdentityPools/github

cd-setup:
	-$(GCLOUD) iam service-accounts create github-deployer --display-name="GitHub Actions deploy (M5 CD)"
	$(GCLOUD) projects add-iam-policy-binding $(GCP_PROJECT) --condition=None \
		--member=serviceAccount:$(DEPLOY_SA) --role=roles/artifactregistry.writer
	$(GCLOUD) projects add-iam-policy-binding $(GCP_PROJECT) --condition=None \
		--member=serviceAccount:$(DEPLOY_SA) --role=roles/container.developer
	gcloud storage buckets add-iam-policy-binding gs://$(GCS_BUCKET) --project=$(GCP_PROJECT) \
		--member=serviceAccount:$(DEPLOY_SA) --role=roles/storage.objectViewer
	-$(GCLOUD) iam workload-identity-pools create github --location=global \
		--display-name="GitHub Actions"
	-$(GCLOUD) iam workload-identity-pools providers create-oidc github-repo --location=global \
		--workload-identity-pool=github --issuer-uri=https://token.actions.githubusercontent.com \
		--attribute-mapping=google.subject=assertion.sub,attribute.repository=assertion.repository \
		--attribute-condition="assertion.repository=='$(GITHUB_REPO)'"
	$(GCLOUD) iam service-accounts add-iam-policy-binding $(DEPLOY_SA) \
		--role=roles/iam.workloadIdentityUser \
		--member="principalSet://iam.googleapis.com/$(WIF_POOL)/attribute.repository/$(GITHUB_REPO)"
	@echo "Set these repository variables (GitHub > Settings > Secrets and variables > Actions > Variables):"
	@echo "  GCP_WIF_PROVIDER = $(WIF_POOL)/providers/github-repo"
	@echo "  GCP_DEPLOY_SA    = $(DEPLOY_SA)"

# --no-allow-unauthenticated: only callers with run.invoker (the API's service account) get in.
# CPU or one NVIDIA L4, per serving.model_server.gpu (gpu_flags above). On CPU, billing is per
# request. Cloud Run requires instance-based billing with a GPU: an instance is billed from start
# until it scales to zero, idle minutes included, so max-instances is the cost cap. No zonal
# redundancy: cheaper, and needs its own quota (denied 2026-11-10, so the deploy is on CPU).
# --cpu-boost speeds up a cold start. concurrency = n_candidates keeps the candidates of one
# brief on one instance, whose Ollama has exactly that many parallel slots.
deploy-model:
	$(GCLOUD) run deploy scriptcue-model --region=$(GCP_REGION) --image=$(MODEL_IMAGE) \
		--service-account=$(MODEL_SA) \
		--no-allow-unauthenticated --port=8080 --execution-environment=gen2 --cpu-boost $(gpu_flags) \
		--cpu=$(call serving,model_server.cpu) --memory=$(call serving,model_server.memory) \
		--timeout=$(call serving,model_server.timeout_s) \
		--min-instances=$(call serving,model_server.min_instances) \
		--max-instances=$(call serving,model_server.max_instances) \
		--concurrency=$(call serving,n_candidates) \
		--set-env-vars=OLLAMA_NUM_PARALLEL=$(call serving,n_candidates) \
		--labels=component=model-server,commit=$(GIT_COMMIT)

# Public (--allow-unauthenticated = allUsers get run.invoker; setting it needs run.admin, so a
# redeploy by someone without it warns and keeps the existing binding). The scorer is read from
# the bucket (STORAGE_MODE=gcs, serving.scorer_version); the model server is called with the
# API's own ID token. Its timeout covers a cold model server plus one retry of a variant.
# ^;^ makes ";" the separator between variables, because CORS_ORIGINS itself contains commas.
deploy-api:
	$(GCLOUD) run deploy scriptcue-api --region=$(GCP_REGION) --image=$(API_IMAGE) \
		--service-account=$(API_SA) \
		--allow-unauthenticated --port=9000 --execution-environment=gen2 --cpu-boost \
		--cpu=$(call serving,api_service.cpu) --memory=$(call serving,api_service.memory) \
		--timeout=$(call serving,api_service.timeout_s) \
		--min-instances=$(call serving,api_service.min_instances) \
		--max-instances=$(call serving,api_service.max_instances) \
		--set-env-vars='^;^MODEL_MODE=remote;MODEL_SERVER_URL=$(model_url);STORAGE_MODE=gcs;GCS_BUCKET=$(GCS_BUCKET);SCORER_VERSION=$(call serving,scorer_version);GIT_COMMIT=$(GIT_COMMIT);GCP_PROJECT=$(GCP_PROJECT);CORS_ORIGINS=$(web_origins)' \
		--labels=component=api-service,commit=$(GIT_COMMIT)

# Static files only: public, small, request-based billing, no GCP roles.
deploy-web:
	$(GCLOUD) run deploy scriptcue-web --region=$(GCP_REGION) --image=$(WEB_IMAGE) \
		--service-account=$(WEB_SA) --allow-unauthenticated --port=3000 \
		--cpu=$(call serving,web.cpu) --memory=$(call serving,web.memory) \
		--min-instances=$(call serving,web.min_instances) --max-instances=$(call serving,web.max_instances) \
		--labels=component=frontend,commit=$(GIT_COMMIT)
	@echo "ScriptCue: $(web_url)"

# All three, model first (the API needs its URL). Images must already be pushed.
deploy: deploy-model deploy-api deploy-web

# Smoke tests against the deployed services (tests/deployed/; ~1 min, one real generate).
test-deployed:
	SCRIPTCUE_API_URL=$(api_url) SCRIPTCUE_MODEL_URL=$(model_url) \
		SCRIPTCUE_WEB_URL=$(web_url) SCRIPTCUE_WEB_ORIGINS=$(web_url),$(web_url_legacy) \
		uv run pytest -q tests/deployed -rs

# ---- M3.9 monitoring: log-based metrics + dashboard (config/monitoring/, docs/monitoring.md) ----
# Configuration only, free. Re-runnable: an existing metric or dashboard is updated in place.
DASHBOARD = $(shell $(GCLOUD) monitoring dashboards list --filter='displayName="ScriptCue serving"' --format='value(name)' 2>/dev/null | head -1)

monitoring-setup:
	@for f in config/monitoring/metrics/*.yaml; do \
		n=$$(basename $$f .yaml); \
		if $(GCLOUD) logging metrics describe $$n >/dev/null 2>&1; then \
			$(GCLOUD) logging metrics update $$n --config-from-file=$$f; \
		else \
			$(GCLOUD) logging metrics create $$n --config-from-file=$$f; \
		fi; \
	done
	@# an update must carry the dashboard's current etag, so it is read and added to the JSON
	@if [ -n "$(DASHBOARD)" ]; then \
		etag=$$($(GCLOUD) monitoring dashboards describe $(DASHBOARD) --format='value(etag)'); \
		$(GCLOUD) monitoring dashboards update $(DASHBOARD) --config="$$(uv run --quiet python -c \
			"import json, sys; d = json.load(open('config/monitoring/dashboard.json')); d['etag'] = sys.argv[1]; print(json.dumps(d))" \
			$$etag)"; \
	else \
		$(GCLOUD) monitoring dashboards create --config-from-file=config/monitoring/dashboard.json; \
	fi
