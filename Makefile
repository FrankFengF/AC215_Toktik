#   make pipeline          full data pipeline  -> data/{raw,processed,scorer,eval}/v1/
#   make pipeline-sample   500-row smoke test  -> data/{raw,processed,scorer,eval}/sample/
#   make baseline          M2.10 zero-shot baseline only (CPU, ~30-60 min for 5 briefs)
#   make test / make lint

# Recorded in every manifest.json.
export GIT_COMMIT := $(shell git rev-parse --short HEAD)

# Own "sample" version so it never overwrites v1; local only.
SAMPLE_ENV := -e SAMPLE_N=500 -e DATA_VERSION=sample -e STORAGE_MODE=local

.PHONY: pipeline pipeline-sample baseline test lint

.env:
	cp .env.example .env

# Writes where .env says; set STORAGE_MODE=gcs in .env to write to the bucket (VM only for now).
pipeline: .env
	docker compose build
	docker compose run --rm data_ingestion
	docker compose run --rm preprocess
	docker compose run --rm scorer
	docker compose run --rm trainer

pipeline-sample: .env
	docker compose build
	docker compose run --rm $(SAMPLE_ENV) data_ingestion
	docker compose run --rm $(SAMPLE_ENV) preprocess
	docker compose run --rm $(SAMPLE_ENV) scorer
	docker compose run --rm $(SAMPLE_ENV) -e BASELINE_N=1 trainer

# Reuses processed/ and scorer/ from an earlier `make pipeline`.
baseline: .env
	docker compose build trainer
	docker compose run --rm trainer

test:
	uv run pytest -q

lint:
	uv run ruff check .
