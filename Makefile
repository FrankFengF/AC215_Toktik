#   make pipeline          full data pipeline  -> data/{raw,processed,scorer}/v1/
#   make pipeline-sample   500-row smoke test  -> data/{raw,processed,scorer}/sample/
#   make upload           copy data/<stage>/<version>/ to gs://$GCS_BUCKET/ (for STORAGE_MODE=gcs)
#   make scorer-permutation  leakage check for the deployed scorer -> data/scorer/v1/permutation.json
#   make app               api_service (:9000) + frontend (:3000), open http://localhost:3000
#   make down              stop the app
#   make run               pipeline-sample, then app scored by scorer/sample/
#   make test / make lint

# Recorded in every manifest.json.
export GIT_COMMIT := $(shell git rev-parse --short HEAD)

# Own "sample" version so it never overwrites v1; local only.
SAMPLE_ENV := -e SAMPLE_N=500 -e DATA_VERSION=sample -e STORAGE_MODE=local

.PHONY: pipeline pipeline-sample upload scorer-permutation app down run test lint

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

test:
	uv run pytest -q

lint:
	uv run ruff check .
