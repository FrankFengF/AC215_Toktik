# data_ingestion (M2.5)

Downloads the TikTok metadata table from Hugging Face and saves it unchanged as the raw data
version. No cleaning happens here; that is preprocess's job.

| | |
|---|---|
| Source | [`Shofo/shofo-tiktok-general-small`](https://huggingface.co/datasets/Shofo/shofo-tiktok-general-small), pinned to revision `93625fe8…` (`dataset.revision` in `config/pipeline.yaml`) |
| Downloads | `metadata.parquet` only (`allow_patterns: ["*.parquet"]`) — never the video files |
| Output | `raw/<version>/metadata.parquet` (57,960 rows × 17 columns in v1) and `raw/<version>/manifest.json` |
| Data version | `DATA_VERSION` (env) or `data_version` (config), currently `v1`; tracked by DVC in `data/raw/v1.dvc` |
| Code | [`ingest.py`](ingest.py) |

The manifest records the exact HF commit that was downloaded (`extra.hf_revision`), the row
count, the columns and the git commit of the code, so every raw version can be traced to a
dataset snapshot.

## Run

```bash
# Docker (from the repo root; the build context is src/)
docker compose build data_ingestion
docker compose run --rm data_ingestion

# Without Docker
uv run --project src/data_ingestion python src/data_ingestion/ingest.py
```

`make pipeline` runs this container first, followed by preprocess and scorer.

## Settings

| Variable | Default | Effect |
|---|---|---|
| `STORAGE_MODE` | `local` | `local` writes to `./data`, `gcs` writes to `gs://$GCS_BUCKET` |
| `DATA_VERSION` | `v1` | output folder `raw/<version>/` |
| `SAMPLE_N` | empty | keep only N rows (fixed seed `dataset.sample_seed`) for fast debug runs |
| `HF_TOKEN` | empty | optional; the dataset is public |

## Tests

`tests/unit/test_ingest.py` (run all tests with `uv run pytest -q` from the repo root).
