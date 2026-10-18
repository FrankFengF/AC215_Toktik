# ScriptCue

**Engagement-guided short-form video script generation** — AC215 Fall 2026 team project
(Frank Feng, Kaiyuan Huang, Nate Hu, Krystal Qiu).

A user enters a campaign brief (product, audience, tone, length, metric to optimize). ScriptCue
returns a structured short-video script: hook, storyboard scenes, voiceover, on-screen text, CTA and
estimated duration. We build preference pairs from historical TikTok engagement
([Shofo/shofo-tiktok-general-small](https://huggingface.co/datasets/Shofo/shofo-tiktok-general-small))
and fine-tune an open-source LLM (Qwen2.5-1.5B-Instruct) with SFT → DPO.

> Status: **Milestone 2 in progress** — see [docs/status.md](docs/status.md).

## Repository layout

```
config/pipeline.yaml   thresholds, model names, hyperparameters
src/shared/            schemas (Brief/Script/PreferencePair/Manifest), io_utils, manifest
src/<component>/       one container per pipeline stage / service (Dockerfile + pyproject.toml + uv.lock)
tests/                 unit / integration / system
docs/                  setup, status, decisions, experiments, per-milestone evidence; plan PDFs in docs/plan/
```

## Getting started

- Cloud + VM setup and new-member onboarding: [docs/setup.md](docs/setup.md)
- Local dev environment:

```bash
cp .env.example .env
uv sync
uv run pytest -q
```

## Data versioning

Every stage writes its output to a versioned directory (`gs://scriptcue-ac215/<stage>/<version>/`)
together with a `manifest.json` recording the input version, parameters, git commit and row counts.

| Container | Reads | Writes |
|---|---|---|
| data_ingestion | HF dataset (pinned revision) | `raw/v1/` |
| preprocess | `raw/v1/` | `processed/v1/videos.parquet` |
| brief_builder | `processed/v1/` | `briefs/v1/` |
| preference_builder | `briefs/v1/` | `prefs/v1/{shares,comments,saves}/` |
| scorer | `processed/v1/videos.parquet` | `scorer/v1/{model.joblib,metrics.json}` |

## Data pipeline (M2.5–M2.6, M2.9)

```bash
cp .env.example .env                          # STORAGE_MODE=local writes to ./data
docker compose build
docker compose run --rm data_ingestion        # HF metadata.parquet -> data/raw/v1/
docker compose run --rm preprocess            # -> data/processed/v1/videos.parquet
docker compose run --rm scorer                # -> data/scorer/v1/model.joblib (~2 min)
```

Without Docker (from the repo root):
`uv run --project src/data_ingestion python src/data_ingestion/ingest.py`, then
`uv run --project src/preprocess python src/preprocess/preprocess.py`, then
`uv run --project src/scorer python src/scorer/train_scorer.py`.
Set `SAMPLE_N=1000` for a fast run. Scorer design and results: [src/scorer/README.md](src/scorer/README.md).

`processed/v1/videos.parquet` has one row per video (34,525 in v1) with:
`text` (caption + hashtags + on-screen text + transcript, the reward-model input),
`has_transcript`, counts (`views`, `likes`, `comments`, `shares`, `saves`),
`<metric>_rate` = count / views, `<metric>_log_rate` = log10((count + 1) / views) (the
regression targets), and `split` (train / val / test, grouped by creator).
EDA and findings: [notebooks/01_eda.ipynb](notebooks/01_eda.ipynb).

One command (M2.11, see `Makefile`):

```bash
make pipeline          # full run -> data/raw/v1/, data/processed/v1/
make pipeline-sample   # 500-row smoke test -> data/raw/sample/, data/processed/sample/
make test              # unit tests
make lint              # ruff
```

`make pipeline-sample` writes to its own `sample` version and always runs locally, so it never
overwrites the real `v1` data. `make app` / `make run` are added with the app skeleton (M2.13).
