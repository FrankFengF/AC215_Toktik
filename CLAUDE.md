# CLAUDE.md — ScriptCue working conventions

For Claude (and teammates) working in this repo. The full project plan ("the plan") is
`docs/plan/ScriptCue_AC215_Project_Plan.pdf`. It is **not tracked in git** — get it from the team
chat and drop it into `docs/plan/` (the path is git-ignored). The MS1 proposal is tracked at
`docs/plan/AC215_MS1_Proposal.pdf`.
When a teammate says "do M2.x from the plan", read that step in the plan before writing anything.

## Project in one sentence
User enters a campaign brief → ScriptCue returns a structured short-video script (hook / scenes /
voiceover / on-screen text / CTA / duration). Preference pairs are built from historical TikTok
engagement (Shofo/shofo-tiktok-general-small, metadata parquet only) and used to fine-tune
Qwen/Qwen2.5-1.5B-Instruct with SFT → DPO (LoRA). **No RAG** (agreed with TF on 10/8).

Team: Frank Feng, Kaiyuan Huang, Nate Hu, Krystal Qiu. Deadlines (22:00 ET): MS2 10/20, MS3 11/12,
MS4 12/1, MS5 12/11 (Showcase 12/10).

## Before starting any step
1. Read the step in the plan, plus chapter 1 (decisions) and chapter 3 (layout and data formats).
2. Check `README.md`, `docs/status.md` (progress), `docs/decisions.md` (decision log) and existing code.
   **The repo is the source of truth**; if it conflicts with the plan, point it out before changing anything.
3. Only ask questions when truly blocked; otherwise use defaults from the plan /
   `config/pipeline.yaml` / `.env.example`, and say which defaults were used.
4. When a step is done, tick it in `docs/status.md` with one line: what was done / where the output is.
   Record new decisions in `docs/decisions.md` (date + decision + reason).

## Code requirements
- Deliver complete, runnable files. Every file starts with a docstring: Purpose / Inputs / Outputs / Run.
- Style: sectioned and commented (`# ---- 1. xxx ----`), key lines explained; no over-abstracted
  framework code — every teammate must be able to explain each line in TF Q&A.
- Paths, bucket, versions, model names and thresholds come from env vars or `config/pipeline.yaml`; never hard-coded.
- Read/write data only through `src/shared/io_utils.py` (`data_path(...)`, `read_parquet`,
  `write_jsonl`, ...). It switches between local `./data` and `gs://$GCS_BUCKET` via `STORAGE_MODE=local|gcs`.
- Data formats only via the pydantic models in `src/shared/schemas.py` (Brief / Script /
  PreferencePair / Manifest). Format changes happen there only.
- Every stage writes `manifest.json` to its output directory (`src/shared/manifest.py`): stage,
  data_version, input_version, git_commit, params, row_counts, output_files.
- Every container supports `SAMPLE_N` (process only N rows with a fixed seed) for local debugging and CI.
- Add tests with new features (`tests/unit/`, mandatory from MS3) and update the README.
- **Everything committed to this repo is in English** (code, comments, docs, commit messages).

## Container conventions
- One container per component in `src/<name>/`: `Dockerfile` + its own `pyproject.toml` + `uv.lock`;
  base image `python:3.11-slim`; `uv sync --frozen`; entrypoint `uv run python <script>.py`.
- Build context is `src/`; Dockerfiles do `COPY shared/ ./shared/`, so `from shared.schemas import ...`
  works the same in containers, tests and locally.
- `docker-compose.yml` uses `env_file: .env` and mounts `./data:/app/data`; GIT_COMMIT is passed by the Makefile.
- The root `pyproject.toml` is the dev environment only (shared deps + pytest + ruff): `uv sync && uv run pytest`.

## Secrets (important)
- No secret (HF token, W&B key, ...) ever goes into git; only `.env.example` is committed. `.env` is git-ignored.
- **No service-account key files for GCP** (deviation from plan M2.1, see `docs/decisions.md`):
  on the VM, containers use the attached service account `scriptcue-pipeline`; on laptops use
  `gcloud auth application-default login`.

## GCP environment (created 2026-10-12)
| Item | Value |
|---|---|
| Project ID | `scriptcue-ac215` (free-trial billing, expires ~2026-12-09 — upgrade before then) |
| Region / Zone | `us-central1` / `us-central1-a` |
| Bucket | `gs://scriptcue-ac215` (layout in plan 3.3: raw/ processed/ briefs/ prefs/ scorer/ models/ eval/) |
| Artifact Registry | `us-central1-docker.pkg.dev/scriptcue-ac215/scriptcue` |
| Service account | `scriptcue-pipeline@scriptcue-ac215.iam.gserviceaccount.com` |
| Dev VM | `scriptcue-dev` (e2-standard-4, Ubuntu 22.04, Docker/uv/Claude Code installed); shared data dir `/srv/scriptcue` |
| GPU | Not requested yet (unavailable on free trial; request L4 quota after upgrading billing) |

When Claude runs on the `scriptcue-dev` VM it can run `gcloud` / `docker compose` / `make` directly;
in environments without GCP access it writes code and command lists for a teammate to run.
**Remind teammates to stop the VM when done:** `gcloud compute instances stop scriptcue-dev --zone=us-central1-a`.

## Git conventions
- `main` is stable; work on `feat/<step-id>-<short-name>` branches (e.g. `feat/M2.4-eda`) merged via PR.
- Before each milestone deadline, branch `milestone2` / `milestone3` / `milestone4` from `main`.
- Commit messages in English: `[M2.4] add preprocess filters`.

## Common commands
```bash
uv sync                      # root dev environment
uv run pytest -q             # tests
uv run ruff check .          # lint
cp .env.example .env         # first-time config
```
