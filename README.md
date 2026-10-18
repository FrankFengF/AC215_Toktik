# ScriptCue

**Engagement-guided short-form video script generation** — AC215 Fall 2026 team project
(Frank Feng, Kaiyuan Huang, Nate Hu, Krystal Qiu).

A user enters a campaign brief (product, audience, tone, length, metric to optimize). ScriptCue
returns a structured short-video script: hook, storyboard scenes, voiceover, on-screen text, CTA and
estimated duration. We build preference pairs from historical TikTok engagement
([Shofo/shofo-tiktok-general-small](https://huggingface.co/datasets/Shofo/shofo-tiktok-general-small))
and fine-tune an open-source LLM (Qwen3.5-2B) with SFT → DPO.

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

Three layers, from coarse to fine:

1. **Versioned directories.** Every stage writes to `<stage>/<version>/` (locally `data/...`,
   in the cloud `gs://scriptcue-ac215/...`). A new version (`v2`, ...) is created only when a
   stage's output changes; adding a downstream stage does not bump upstream versions.
2. **`manifest.json` in every output directory** (`src/shared/manifest.py`): stage,
   `data_version`, `input_version`, `git_commit`, parameters and row counts. Chaining
   `input_version → data_version` gives the lineage. The raw manifest also records the pinned
   HF revision (`extra.hf_revision`), i.e. the dataset snapshot ID.
3. **DVC** (M2.12) tracks the content hash of each data directory. Git stores only small
   pointer files (`data/raw/v1.dvc`, `data/processed/v1.dvc`, each with an md5); the data
   itself is pushed to the DVC remote `gs://scriptcue-ac215/dvc`.

Which data version each container uses:

| Container | Reads | Writes | Tracked by DVC |
|---|---|---|---|
| data_ingestion | HF `Shofo/shofo-tiktok-general-small` @ `93625fe8…` | `raw/v1/` | `data/raw/v1.dvc` |
| preprocess | `raw/v1/` | `processed/v1/videos.parquet` | `data/processed/v1.dvc` |
| scorer | `processed/v1/videos.parquet`, modeling subset | `scorer/v1/{model.joblib,metrics.json}` | `data/scorer/v1.dvc` |
| brief_builder | `processed/v1/`, modeling subset | `briefs/v1/` | — |
| preference_builder | `briefs/v1/` | `prefs/v1/{shares,comments,saves}/` | — |
| trainer (M2.10 zero-shot baseline) | `processed/v1/` + `scorer/v1/` + `Qwen/Qwen3.5-2B` @ `15852e8c` | `eval/v1/zero_shot/{results.jsonl,report.json}` | — (results copied to `docs/ms2/baseline/`) |

**Sample version.** `make pipeline-sample` runs the same stages on 500 raw rows (`SAMPLE_N=500`,
fixed seed) into `<stage>/sample/` instead of `v1/`. `data/raw/sample.dvc` and
`data/processed/sample.dvc` track the sample inputs (500 raw → 310 processed rows) for tests
and CI. `scorer/sample` is not tracked: it rebuilds in seconds, and `model.joblib` bytes differ
between identical runs, so its hash would change on every re-run.

**Modeling subset.** preprocess keeps all 34,525 videos. Every modeling stage (scorer,
brief_builder, preference_builder) then reads the same subset — videos with a transcript of
≥ 15 words (`modeling_subset` in `config/pipeline.yaml`, applied by
`src/shared/subset.py:select_modeling_rows`, 8,919 rows in v1). The filter and its row counts
are recorded in each consumer's manifest, so it does not create a new `processed` version;
see section 8 of the EDA notebook and `docs/decisions.md` (2026-10-18).

Getting the exact data without re-running the pipeline (needs
`gcloud auth application-default login` once on a laptop):

```bash
uv sync
uv run dvc pull                       # all tracked data (v1 + sample)
uv run dvc pull data/raw/sample.dvc data/processed/sample.dvc   # only the small sample
uv run dvc status                     # local data matches the committed .dvc files?
```

After a stage produces a new version: `uv run dvc add data/<stage>/<version>`, commit the new
`.dvc` file, then `uv run dvc push`. DVC is already initialised — do **not** run `dvc init` again.

## Data pipeline (M2.5–M2.6, M2.9, M2.10)

```bash
cp .env.example .env                          # STORAGE_MODE=local writes to ./data
docker compose build
docker compose run --rm data_ingestion        # HF metadata.parquet -> data/raw/v1/
docker compose run --rm preprocess            # -> data/processed/v1/videos.parquet
docker compose run --rm scorer                # -> data/scorer/v1/model.joblib (~2 min)
docker compose run --rm trainer               # zero-shot baseline -> data/eval/v1/zero_shot/ (CPU, ~20 min)
```

Without Docker (from the repo root):
`uv run --project src/data_ingestion python src/data_ingestion/ingest.py`, then
`uv run --project src/preprocess python src/preprocess/preprocess.py`, then
`uv run --project src/scorer python src/scorer/train_scorer.py`, then
`uv run --project src/trainer python src/trainer/baseline_generate.py`.
Set `SAMPLE_N=1000` for a fast run. Scorer design and results: [src/scorer/README.md](src/scorer/README.md).
Zero-shot baseline design and results: [docs/ms2/baseline/README.md](docs/ms2/baseline/README.md).

`processed/v1/videos.parquet` has one row per video (34,525 in v1) with:
`text` (caption + hashtags + on-screen text + transcript, the reward-model input),
`has_transcript`, counts (`views`, `likes`, `comments`, `shares`, `saves`),
`<metric>_rate` = count / views, `<metric>_log_rate` = log10((count + 1) / views) (the
regression targets), and `split` (train / val / test, grouped by creator).
EDA and findings: [notebooks/01_eda.ipynb](notebooks/01_eda.ipynb).

One command (M2.11, see `Makefile`):

```bash
make pipeline          # full run -> data/{raw,processed,scorer,eval}/v1/
make pipeline-sample   # 500-row smoke test (1 baseline brief) -> data/*/sample/
make baseline          # only the M2.10 zero-shot baseline, on existing processed/ + scorer/
make test              # unit tests
make lint              # ruff
```

`make pipeline-sample` writes to its own `sample` version and always runs locally, so it never
overwrites the real `v1` data. `make app` / `make run` are added with the app skeleton (M2.13).
