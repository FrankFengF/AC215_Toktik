# Status checklist

Tick a step when its "done criteria" in the plan is met, and add one line: what was done / where the output is.
Roles: A infra, B data, C synthetic data, D modeling & app (assign names below).

| Role | Owner |
|---|---|
| A Infrastructure | Frank (tentative) |
| B Data | TBD |
| C Synthetic data | TBD |
| D Modeling & app | TBD |

## Milestone 2 — MLOps infrastructure (due 10/20 22:00 ET)

- [ ] **M2.1** GCP & team setup
  - [x] Project `scriptcue-ac215`, budget alerts, APIs, bucket, Artifact Registry, service account — 2026-10-12, see docs/setup.md
  - [x] GitHub repo `FrankFengF/Scriptcue`
  - [x] Teammates invited to GitHub (collaborators) — 2026-10-12
  - [ ] Teammates added to GCP (IAM)
  - [ ] Branch protection on `main`
  - [ ] GPU quota request (needs billing upgrade, ~10/20)
  - [ ] W&B team project `scriptcue`
- [ ] **M2.2** VMs & dev environment
  - [x] CPU VM `scriptcue-dev` (e2-standard-4) with Docker, uv, Claude Code — 2026-10-12
  - [x] docs/setup.md
  - [ ] Screenshot `docs/ms2/screenshots/vm_running.png` + `docker ps` on VM
  - [ ] A teammate follows docs/setup.md end-to-end in < 30 min
  - [ ] GPU VM (after quota)
- [x] **M2.3** Repo skeleton & shared modules — 2026-10-12: directory layout, .gitignore, .env.example, config/pipeline.yaml, src/shared/{schemas,io_utils,manifest}.py, tests/unit/test_shared.py, CLAUDE.md
- [x] **M2.4** EDA — 2026-10-13: notebooks/01_eda.ipynb (missing transcripts, views, language, filter funnel, rate distributions, creator-alone R²), figures in docs/ms2/eda/
- [x] **M2.5** Container data_ingestion — 2026-10-13: src/data_ingestion/ (pinned HF revision, metadata parquet only, SAMPLE_N, manifest) → data/raw/v1/ (57,960 rows); log docs/ms2/logs/data_ingestion_v1.log; uploaded to GCS 2026-10-18 (`make upload`)
- [x] **M2.6** Container preprocess — 2026-10-13: src/preprocess/ (filters, combined text + has_transcript, likes/comments/shares/saves per view + log10, creator-grouped split) → data/processed/v1/videos.parquet (34,525 rows); log docs/ms2/logs/preprocess_v1.log; uploaded to GCS 2026-10-18 (`make upload`)
- [ ] **M2.7** Container brief_builder
  - Note 2026-10-18: sample from `processed/v1/modeling.parquet` via `shared.subset.load_modeling_rows` (transcript ≥ 15 words). Plan's "prefer is_marketing" is nearly vacuous: only 142 train rows with a transcript are marketing — decide a replacement before building.
- [ ] **M2.8** Container preference_builder
- [ ] **M2.9** Baseline 1: engagement scorer
  - [x] Merged into `src/scorer/` on shared config/io/manifest; grouped-CV ridge alpha — 2026-10-18, results in docs/ms2/scorer/
  - [x] v1 (TF-IDF + ridge) is the deployed scorer; results and ladder in `docs/experiments.md` §1
  - [x] 🔬 **v2 (fine-tuned encoder) — tried and CLOSED as a negative result. Not merged.**
        Branch `research/M2.9-v2-encoder`, kept for the MS3 report. 14 configurations
        (DistilBERT; loss ∈ {mse, pairwise ranking, both}; lr ∈ {5e-6, 2e-5, 5e-5}; ±layer
        freezing; 4 epochs; A100). None beat v1 on within-creator metrics: best encoder 0.516 vs
        v1 0.576, a gap of 4.8x the measured noise floor, in the same direction every time. The
        whole grid spans only 2.7 noise units, so no configuration separated from any other. The
        ranking objective, added specifically to remove the creator shortcut, came out worst on
        both axes — that hypothesis is falsified. Write-up in `docs/experiments.md` §3.
        **v1 (TF-IDF + ridge) stays the scorer; no further encoder work is planned for MS2.**
  - [x] Deployed target variant pinned to `creator_resid` (decisions.md 2026-10-18)
  - [x] v4 / v5 (2026-11-03): one composite metric, three-label training, `rand_pair` primary with a `wc_pair` floor;
        all rungs retrained and scored on val + test (notebooks 04 / 05, W&B `scriptcue-scorer`,
        `docs/experiments.md` §8–§9). **Selected: TF-IDF + MiniLM ridge, `creator_resid`.**
  - [ ] Implement the selected scorer in `src/scorer/` (adds MiniLM to the scorer / api_service images); v1 stays deployed until then
  - [x] Shared modeling subset (transcript ≥ 15 words), rerun in Docker — 2026-10-18, 8,919 rows, results docs/ms2/scorer/
  - [x] Container: src/scorer/Dockerfile, compose service `scorer`, in `make pipeline` after preprocess — 2026-10-18; full v1 run in Docker ~2 min → data/scorer/v1/
- [ ] **M2.10** Baseline 2: open LLM zero-shot (optional SFT)
- [ ] **M2.11** One-command pipeline (docker compose + Makefile)
  - [x] Makefile: `pipeline`, `pipeline-sample` (500 rows → `data/*/sample/`), `test`, `lint` — 2026-10-14
  - [ ] Clean-VM run of `make pipeline-sample` + log `docs/ms2/logs/pipeline_run_<date>.log`
  - [ ] `make app` / `make run` (with M2.13)
- [x] **M2.12** Data version tracking (manifests + DVC)
  - [x] Manifests with `git_commit` (re-ran `make pipeline` at `072be7a`; parquet md5 unchanged), DVC init, `data/raw/v1.dvc` + `data/processed/v1.dvc`, remote `gs://scriptcue-ac215/dvc`, README "Data versioning" table — 2026-10-17
  - [x] `dvc push` to GCS — 2026-10-17, 311 MB in `gs://scriptcue-ac215/dvc`
  - [x] `data/scorer/v1.dvc` — 2026-10-18: scorer re-run in Docker at `93e78d4` on the DVC `processed/v1`; metrics.json byte-identical to docs/ms2/scorer/, predictions identical; pushed to the DVC remote
  - [x] EDA sections 8–10 use the shared modeling subset (`select_modeling_rows`) — 2026-10-18
  - [x] Sample data (plan M2.12.2): `data/raw/sample.dvc` + `data/processed/sample.dvc` from `make pipeline-sample` at `8feb806` (500 → 310 rows), pushed — 2026-10-18
  - [x] `STORAGE_MODE=gcs` works: `make upload` copies `data/<stage>/{v1,sample}/` to `gs://scriptcue-ac215/<stage>/<version>/`; checked with the scorer container in gcs mode on `sample` — 2026-10-18
  - [x] preprocess saves the modeling subset as `processed/<version>/modeling.parquet` (v1: 8,919 rows); scorer loads it via `shared.subset.load_modeling_rows`; scorer metrics unchanged — 2026-10-18
  - [x] Docs for data access after PR #5: README (dvc pull / `STORAGE_MODE=gcs` / publishing a version, scorer pickle bytes, root-owned dirs), docs/setup.md (`dvc pull` on onboarding), scorer README input, EDA notebook text, docs/ms2/logs/preprocess_v1.log re-run at `f9b2f52` (parquets byte-identical) — 2026-10-18
- [ ] **M2.13** App skeleton: api_service + frontend
- [ ] **M2.14** Docs, evidence, `milestone2` branch, commit hash on Canvas
- [ ] **M2.15** 15-min slides & Q&A rehearsal (10/19)

## Milestone 3 — Integration & deployment (due 11/12)

- [ ] M3.1 W&B integration
- [ ] M3.2 trainer: SFT → DPO
- [ ] M3.3 Vertex AI serverless training
- [ ] M3.4 evaluator
- [ ] M3.5 (optional) GRPO
- [ ] M3.6 Vertex AI Pipelines
- [ ] M3.7 model_server on Cloud Run GPU
- [ ] M3.8 api_service upgrade & deploy
- [ ] M3.9 Monitoring
- [ ] M3.10 API tests
- [ ] M3.11 Docs, screenshots, `milestone3` branch, slides

## Milestone 4 — Design & development (due 12/1)

- [ ] M4.1 Design doc
- [ ] M4.2 Frontend
- [ ] M4.3 Backend refactor
- [ ] M4.4 One-command local start
- [ ] M4.5 CI (GitHub Actions)
- [ ] M4.6 Tests (coverage ≥ 50%)
- [ ] M4.7 Testing doc, `milestone4` branch, slides

## Milestone 5 — Deployment & final delivery (due 12/11, Showcase 12/10)

- [ ] M5.1 Pulumi IaC
- [ ] M5.2 Kubernetes deployment
- [ ] M5.3 Scaling demo
- [ ] M5.4 CI/CD (coverage ≥ 70%)
- [ ] M5.5 Auto-retrain & gate
- [ ] M5.6 Final README
- [ ] M5.7 6-min video
- [ ] M5.8 Medium blog
- [ ] M5.9 Showcase prep
- [ ] M5.10 Submission
