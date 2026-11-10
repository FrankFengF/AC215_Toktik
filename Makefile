#   make pipeline          full data pipeline  -> data/{raw,processed,scorer}/v1/
#   make pipeline-sample   500-row smoke test  -> data/{raw,processed,scorer}/sample/
#   make upload           copy data/<stage>/<version>/ to gs://$GCS_BUCKET/ (for STORAGE_MODE=gcs)
#   make scorer-permutation  leakage check for the deployed scorer -> data/scorer/v1/permutation.json
#   make scorer-reward-probe what the scorer may be used for      -> data/scorer/v1/reward_probe.json
#   make briefs            M2.7 brief_builder with Gemini (COSTS MONEY) -> data/briefs/v1/
#   make briefs-mock       same stage, no API and no credentials
#   make app               api_service (:9000) + frontend (:3000), open http://localhost:3000
#   make down              stop the app
#   make run               pipeline-sample, then app scored by scorer/sample/
#   make local-model       pull the Ollama model for MODEL_MODE=local (runs on the host)
#   make test / make lint
#   make coverage          tests plus line coverage of preprocess, scorer and api_service
#   make vertex-pipeline   M3.6 Vertex AI pipeline: preprocess -> train scorer -> gate (README)
#   make vertex-pipeline-sample  same on 500 rows, a few minutes
#   make model-server      build the model_server image (serving.model baked in) and run it on :8080
#   make deploy-model      build for linux/amd64, push, deploy the private scriptcue-model service

# Recorded in every manifest.json.
export GIT_COMMIT := $(shell git rev-parse --short HEAD)

# Own "sample" version so it never overwrites v1; local only.
SAMPLE_ENV := -e SAMPLE_N=500 -e DATA_VERSION=sample -e STORAGE_MODE=local

.PHONY: pipeline pipeline-sample upload scorer-permutation scorer-reward-probe briefs briefs-mock app down run local-model test lint vertex-pipeline vertex-pipeline-sample model-server-image model-server deploy-model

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
# containers on a Mac cannot use the GPU). Pulls OLLAMA_MODEL from .env (default qwen2.5:1.5b).
OLLAMA_MODEL ?= $(or $(shell sed -n 's/^OLLAMA_MODEL=//p' .env 2>/dev/null),qwen2.5:1.5b)

local-model: .env
	@command -v ollama >/dev/null || { echo "Install Ollama first: https://ollama.com/download"; exit 1; }
	ollama pull $(OLLAMA_MODEL)

test:
	uv run pytest -q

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

# Local build for this machine's architecture, then serve on http://localhost:8080.
model-server-image:
	docker build -t scriptcue/model_server:latest --build-arg MODEL=$(call serving,model) src/model_server

model-server: model-server-image
	docker run --rm -p 8080:8080 -e OLLAMA_NUM_PARALLEL=$(call serving,n_variants) scriptcue/model_server:latest

# Cloud Run runs linux/amd64; the image is tagged with the commit so a revision can be traced.
# Works from a Mac (the weights stage runs natively, nothing is emulated but one `rm`) or from
# the dev VM (faster push). Once per machine: gcloud auth configure-docker $(GCP_REGION)-docker.pkg.dev
# --no-allow-unauthenticated: only callers with run.invoker (the API's service account) get in.
# Request-based billing (no --no-cpu-throttling): CPU is billed only while a request runs, so an
# idle instance costs nothing and the tests stay in the free tier. --cpu-boost speeds up the
# model load on a cold start. max-instances is the cost cap; concurrency = n_variants keeps the
# variants of one brief on one instance, whose Ollama has exactly that many parallel slots.
deploy-model:
	docker buildx build --platform linux/amd64 --push \
		-t $(REGISTRY)/model_server:$(GIT_COMMIT) --build-arg MODEL=$(call serving,model) src/model_server
	$(GCLOUD) run deploy scriptcue-model --region=$(GCP_REGION) \
		--image=$(REGISTRY)/model_server:$(GIT_COMMIT) \
		--service-account=scriptcue-model@$(GCP_PROJECT).iam.gserviceaccount.com \
		--no-allow-unauthenticated --port=8080 --execution-environment=gen2 --cpu-boost \
		--cpu=$(call serving,model_server.cpu) --memory=$(call serving,model_server.memory) \
		--timeout=$(call serving,model_server.timeout_s) \
		--min-instances=$(call serving,model_server.min_instances) \
		--max-instances=$(call serving,model_server.max_instances) \
		--concurrency=$(call serving,n_variants) \
		--set-env-vars=OLLAMA_NUM_PARALLEL=$(call serving,n_variants) \
		--labels=component=model-server,commit=$(GIT_COMMIT)
