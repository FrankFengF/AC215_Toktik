# preprocess (M2.6)

Cleans the raw TikTok metadata, builds the text the reward model reads, computes the
engagement rates and splits the data into train / val / test by creator.

| | |
|---|---|
| Input | `raw/<version>/metadata.parquet` (from data_ingestion) |
| Output | `processed/<version>/videos.parquet` (34,525 rows in v1), `processed/<version>/modeling.parquet` (the modeling subset, 8,919 rows in v1) and `processed/<version>/manifest.json` |
| Data version | `DATA_VERSION` (env) or `data_version` (config), currently `v1`; tracked by DVC in `data/processed/v1.dvc` |
| Settings | `filters`, `engagement`, `marketing`, `split` in `config/pipeline.yaml` |
| Code | [`preprocess.py`](preprocess.py) |

## Steps

1. **Parse** the JSON columns (`engagement_metrics`, `language`) and clean the text fields.
2. **Build `text`** = caption + hashtags + on-screen text + transcript, each segment labelled
   (`[CAPTION] …`, `[TRANSCRIPT] …`). Missing transcripts are **kept** and flagged with
   `has_transcript` / `transcript_words`, so `videos.parquet` stays general.
3. **Filter**, in order: duplicates, missing counts, `views ≥ 1000`, counts ≤ views, English
   (caption **or** audio language), 5–180 s, not AI-generated, ≥ 5 words of text. The row
   count after every step is written to the manifest (`row_counts.after_*`).
4. **Rates** for likes / comments / shares / saves: `<metric>_rate = count / views` and the
   regression target `<metric>_log_rate = log10((count + 1) / views)`. Also an `is_marketing`
   flag from keywords.
5. **Split** 80 / 10 / 10 **by creator** (seed 42): no creator appears in two splits, so a model
   cannot score well by memorising accounts.
6. **Modeling subset**: rows with a transcript of ≥ 15 words (`modeling_subset` in config,
   `shared/subset.py:select_modeling_rows`) are also saved as `modeling.parquet`, with the same
   columns and split. Scorer, brief_builder and preference_builder load this file
   (`load_modeling_rows`), which checks the filter recorded in the manifest
   (`extra.modeling_subset`) against the current config.

Why these choices: [notebooks/01_eda.ipynb](../../notebooks/01_eda.ipynb) and
[docs/decisions.md](../../docs/decisions.md).

## Run

```bash
# Docker (from the repo root; the build context is src/)
docker compose build preprocess
docker compose run --rm preprocess

# Without Docker
uv run --project src/preprocess python src/preprocess/preprocess.py
```

Run data_ingestion first, or use `make pipeline` to run ingestion → preprocess → scorer.
`SAMPLE_N`, `DATA_VERSION` and `STORAGE_MODE` work as in [data_ingestion](../data_ingestion/README.md#settings).

## Tests

`tests/unit/test_preprocess.py` (run all tests with `uv run pytest -q` from the repo root).
