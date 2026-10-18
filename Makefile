#   make pipeline          full data pipeline  -> data/{raw,processed,scorer}/v1/
#   make pipeline-sample   500-row smoke test  -> data/{raw,processed,scorer}/sample/
#   make test / make lint

# Recorded in every manifest.json.
export GIT_COMMIT := $(shell git rev-parse --short HEAD)

# Own "sample" version so it never overwrites v1; local only.
SAMPLE_ENV := -e SAMPLE_N=500 -e DATA_VERSION=sample -e STORAGE_MODE=local

.PHONY: pipeline pipeline-sample test lint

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

test:
	uv run pytest -q

lint:
	uv run ruff check .
