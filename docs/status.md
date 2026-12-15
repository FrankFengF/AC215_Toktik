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

> **Scope note.** On 2026-10-12 the TF (Javier, after asking Pavlos) scoped MS2 to the course's
> "vision / other teams" track — a robust ingestion + preprocessing pipeline, **one** trained or
> adapted baseline model, and experiment logs. The LLM fine-tuning chain moves to MS3, so
> **brief_builder (M2.7), preference_builder (M2.8) and the zero-shot LLM baseline (M2.10) are not
> MS2 requirements**; they are listed under Milestone 3 as M3.0. See `docs/decisions.md`
> (2026-10-12, and 2026-10-13 for preference_builder) and the course Milestone 2 page.

- [ ] **M2.1** GCP & team setup
  - [x] Project `scriptcue-ac215`, budget alerts, APIs, bucket, Artifact Registry, service account — 2026-10-12, see docs/setup.md
  - [x] GitHub repo `FrankFengF/AC215_Toktik` (renamed from `Scriptcue`)
  - [x] Teammates invited to GitHub (collaborators) — 2026-10-12
  - [ ] Teammates added to GCP (IAM)
  - [ ] Branch protection on `main`
  - [ ] GPU quota request — billing upgraded; Compute Engine L4 (1) and Vertex training L4 (1)
        granted 2026-10-26; Cloud Run L4 requested and **denied** 2026-11-10
  - [ ] W&B team project `scriptcue`
- [ ] **M2.2** VMs & dev environment
  - [x] CPU VM `scriptcue-dev` (e2-standard-4) with Docker, uv, Claude Code — 2026-10-12
  - [x] docs/setup.md
  - [x] Screenshots — 2026-10-19: `docs/ms2/screenshots/Running-vm.png` (GCP console, instance
        running) and `docs/ms2/screenshots/vm_docker_ps.png` (`docker ps` on the VM)
  - [ ] A teammate follows docs/setup.md end-to-end in < 30 min
  - [ ] GPU VM (after quota)
- [x] **M2.3** Repo skeleton & shared modules — 2026-10-12: directory layout, .gitignore, .env.example, config/pipeline.yaml, src/shared/{schemas,io_utils,manifest}.py, tests/unit/test_shared.py, CLAUDE.md
- [x] **M2.4** EDA — 2026-10-13: notebooks/01_eda.ipynb (missing transcripts, views, language, filter funnel, rate distributions, creator-alone R²), figures in docs/ms2/eda/
- [x] **M2.5** Container data_ingestion — 2026-10-13: src/data_ingestion/ (pinned HF revision, metadata parquet only, SAMPLE_N, manifest) → data/raw/v1/ (57,960 rows); log docs/ms2/logs/data_ingestion_v1.log; uploaded to GCS 2026-10-18 (`make upload`)
- [x] **M2.6** Container preprocess — 2026-10-13: src/preprocess/ (filters, combined text + has_transcript, likes/comments/shares/saves per view + log10, creator-grouped split) → data/processed/v1/videos.parquet (34,525 rows); log docs/ms2/logs/preprocess_v1.log; uploaded to GCS 2026-10-18 (`make upload`)
- **M2.7** Container brief_builder — **not an MS2 requirement; moved to MS3** (decisions.md
  2026-10-12). Tracked as M3.0 below.
  - Note 2026-10-18: sample from `processed/v1/modeling.parquet` via `shared.subset.load_modeling_rows` (transcript ≥ 15 words). Plan's "prefer is_marketing" is nearly vacuous: only 128 train rows in the modeling subset are marketing (`is_ad` is false everywhere) — **replacement decided 2026-10-23** (decisions.md): stratify on the observed score with ≤ 3 videos per creator, keep the marketing rows as a quota. Full design under M3.0 below.
- **M2.8** Container preference_builder — **not an MS2 requirement; moved to MS3** (decisions.md
  2026-10-12; the plan 3.4 labels it needs were deferred to it on 2026-10-13). Tracked as M3.0
  below.
- [ ] **M2.9** Baseline 1: engagement scorer
  - [x] Merged into `src/scorer/` on shared config/io/manifest; grouped-CV ridge alpha — 2026-10-18, results in docs/ms2/scorer/
  - [x] v1 (TF-IDF + ridge) is the deployed scorer; results and ladder in `docs/experiments.md` §1
  - [x] 🔬 **v2 (fine-tuned encoder) — tried and CLOSED as a negative result.** 14 configurations
        (DistilBERT; loss ∈ {mse, pairwise ranking, both}; lr ∈ {5e-6, 2e-5, 5e-5}; ±layer freezing;
        4 epochs; A100) all sit at chance within creator: best encoder 0.516 vs v1 0.576, 4.8x the
        measured noise floor. Frozen encoders (v3) locate the loss in the representation. Write-ups:
        `docs/experiments.md` §2, §6, §7; code and notebooks on `research/M2.9-v2-encoder`, not merged.
  - [x] Deployed target variant pinned to `creator_resid` (decisions.md 2026-10-18)
  - [x] Shared modeling subset (transcript ≥ 15 words), rerun in Docker — 2026-10-18, 8,919 rows, results docs/ms2/scorer/
  - [x] Container: src/scorer/Dockerfile, compose service `scorer`, in `make pipeline` after preprocess — 2026-10-18; full v1 run in Docker ~2 min → data/scorer/v1/
- **M2.10** Baseline 2: open LLM zero-shot (optional SFT) — **not an MS2 requirement; moved to
  MS3** (decisions.md 2026-10-12); M2.9's engagement scorer is the baseline MS2 asks for. A
  zero-shot run (Qwen on CPU) is implemented and recorded on branch
  `feat/M2.10-zero-shot-baseline` and is deliberately **not merged** for MS2. Tracked as M3.0
  below.
- [x] **M2.11** One-command pipeline (docker compose + Makefile)
  - [x] Makefile: `pipeline`, `pipeline-sample` (500 rows → `data/*/sample/`), `test`, `lint` — 2026-10-14
  - [x] Clean-VM run on `scriptcue-dev` (fresh clone, new user) — 2026-10-20: `make pipeline-sample` → raw / processed / scorer `sample` with manifests, log `docs/ms2/logs/pipeline_run_2026-10-20.log`; `make run` (pipeline-sample + app, `/health` and `/v1/generate` answered 200) log `docs/ms2/logs/make_run_2026-10-20.log`
  - [x] `make app` / `make down` / `make run` (with M2.13) — 2026-10-18
- [x] **M2.12** Data version tracking (manifests + DVC)
  - [x] Manifests with `git_commit` (re-ran `make pipeline` at `072be7a`; parquet md5 unchanged), DVC init, `data/raw/v1.dvc` + `data/processed/v1.dvc`, remote `gs://scriptcue-ac215/dvc`, README "Data versioning" table — 2026-10-17
  - [x] `dvc push` to GCS — 2026-10-17, 311 MB in `gs://scriptcue-ac215/dvc`
  - [x] `data/scorer/v1.dvc` — 2026-10-18: scorer re-run in Docker at `93e78d4` on the DVC `processed/v1`; metrics.json byte-identical to docs/ms2/scorer/, predictions identical; pushed to the DVC remote
  - [x] EDA sections 8–10 use the shared modeling subset (`select_modeling_rows`) — 2026-10-18
  - [x] Sample data (plan M2.12.2): `data/raw/sample.dvc` + `data/processed/sample.dvc` from `make pipeline-sample` at `8feb806` (500 → 310 rows), pushed — 2026-10-18
  - [x] `STORAGE_MODE=gcs` works: `make upload` copies `data/<stage>/{v1,sample}/` to `gs://scriptcue-ac215/<stage>/<version>/`; checked with the scorer container in gcs mode on `sample` — 2026-10-18
  - [x] preprocess saves the modeling subset as `processed/<version>/modeling.parquet` (v1: 8,919 rows); scorer loads it via `shared.subset.load_modeling_rows`; scorer metrics unchanged — 2026-10-18
  - [x] Docs for data access after PR #5: README (dvc pull / `STORAGE_MODE=gcs` / publishing a version, scorer pickle bytes, root-owned dirs), docs/setup.md (`dvc pull` on onboarding), scorer README input, EDA notebook text, docs/ms2/logs/preprocess_v1.log re-run at `f9b2f52` (parquets byte-identical) — 2026-10-18
- [x] **M2.13** App skeleton: api_service + frontend — 2026-10-18: src/api_service/ (FastAPI `/health`, `/v1/generate`, `MODEL_MODE=mock` (named `stub` until 2026-10-19), M2.9 scorer scores and sorts the 3 variants), src/frontend/ (React + Vite + TS, nginx :3000); `make app`; tests/integration/test_api.py; design + changes from the MS1 mock in docs/ms2/app_design.md; screenshots docs/ms2/screenshots/app_*.png; sample docs/ms2/sample_io/api_generate.json
  - [x] `MODEL_MODE=stub` renamed `mock`: hooks follow the tone, and the UI labels it "Sample output" — 2026-10-19
  - [x] Optional `MODEL_MODE=local` generator (untrained LLM served by Ollama on the host; `make local-model`; readiness in `/health`), the placeholder for the zero-shot / fine-tuned model; default stays `mock`. Not the M2.10 baseline itself (M3.0) — 2026-10-19, docs/ms2/app_design.md "Generators"
  - [x] History tab (MS2 app): last 20 generations in the browser's localStorage (no backend / DB), 5 seeded sample entries, reopen / clear — 2026-10-19, docs/ms2/app_design.md "History"
- [ ] **M2.14** Docs, evidence, `milestone2` branch, commit hash on Canvas
- [ ] **M2.15** 15-min slides & Q&A rehearsal (10/19)

## Milestone 3 — Integration & deployment (due 11/12)

> **Scope revision 2026-10-23.** The plan's MS3 schedule (10/21–10/26 for M3.1–M3.3) was written
> before M3.0 existed: the three containers the TF moved out of MS2 are not in it, so the model
> track starts about a week in debt. The items below are re-scoped against that, and against the
> measurements in `docs/experiments.md` §4. Every change is a row in `docs/decisions.md`
> (2026-10-23). Two of them are cuts, not deferrals: **GRPO is removed** because the scorer is
> gameable by CTA wording, and the **GPU serving path is demoted** because the quota is still not
> secured. 🛑 **Blocked as of 2026-10-23: the project's Agent Platform (Vertex AI) access is
> restricted** after the brief_builder run, so brief_builder's Gemini path and M3.4's Gemini judge
> are both unavailable until the appeal clears — the single biggest risk to this milestone. Headline: **DPO trains `shares` only** — shares is the metric that corresponds to reach
> beyond the existing audience, which is what a marketing brief asks for; per-metric
> personalisation comes from the scorer at ranking time, not from the generator.
>
> **Revised 2026-11-03:** DPO trains one adapter on the 0.2 / 0.3 / 0.5 composite of observed
> engagement instead of shares only (decisions.md 2026-11-03). Per-metric personalisation still
> comes from the ranker.

- [x] **M3 final scorer model** — 2026-11-03: TF-IDF + frozen MiniLM ridge, `creator_resid`
      (`scorer.deploy_model: tfidf_minilm`), selected on one composite label (0.2·likes + 0.3·comments
      + 0.5·shares, train percentiles) by random-pair accuracy with within-creator accuracy above
      chance (decisions.md 2026-11-03; `docs/experiments.md` §8–§9; notebooks 04/05 on `research/M2.9-v2-encoder`).
      M2.9's v1 is still trained as the comparison row. `train_scorer.py` logs to W&B (project
      `scriptcue-scorer`) when `WANDB_API_KEY` is set
  - [ ] Retrain `data/scorer/v1` with the final model in Docker, then `dvc add` / `dvc push` / `make upload`
- [ ] **M3.0** Carried over from MS2 by TF guidance (decisions.md 2026-10-12) — **critical path,
      everything below depends on it**
  - [x] Container brief_builder (plan M2.7) — 2026-10-23: `src/brief_builder/`
        (`prompts` / `scripts` / `sampling` / `generators` / `build_briefs`), compose service,
        `make briefs` (Gemini) and `make briefs-mock`; `shared/observed_score.py` and
        `schemas.BriefRecord` added. Mock run on `processed/v1`: 8,919 → 6,614 in band → 6,598
        after the language filter → **2,600 briefs, 100% schema-valid**, recall/precision 1.0 by
        construction. 153 unit tests. Container verified on `scriptcue-dev`.
        **Gemini verified on 20 videos** (`gemini-3.7-flash`, 2026-10-23): 100% schema-valid,
        recall/precision median 1.000 (min 0.924 / 1.000), hook 3.0 s median.
        🛑 **The full run was cut off: the project's Vertex access is restricted** (decisions.md
        2026-10-23). 205 / 2,600 briefs were written before the cut-off and are kept; `make briefs`
        must not be re-run until the appeal clears. Design: duration band
        11–75 s mapped to 15/30/60 with times rescaled to `length_s`; `on_screen_text` always empty;
        `prefer_marketing` dropped as a sort key (128 / 7,270 train rows); sampling stratified on the
        observed score with ≤ 3 videos per creator; one Gemini call per video returning Brief + Script
        with the model choosing only the text segmentation (code computes all times); fidelity gate
        (voiceover unigram recall vs transcript ≥ 0.8, hashtags a subset of the video's);
        `BRIEF_BUILDER_MODE=mock` so the stage runs in CI without credentials or cost; resumable by
        `video_id`. Done criteria: schema validity ≥ 95% **and** median voiceover recall ≥ 0.9
  - [ ] Container preference_builder (plan M2.8) — labels from **observed** engagement only
        (decisions.md 2026-10-23); score per metric = shrunk creator residual → z, and pairs are
        ordered on the 0.2 / 0.3 / 0.5 composite of those (decisions.md 2026-11-03); prefer
        within-creator pairs (26,968 available in train) and gate cross-creator pairs on a margin;
        **plan option B (on-policy pairs scored by the scorer) is cut**
  - [ ] Reserve the videos behind DPO val/test pairs from the SFT training set (decisions.md 2026-10-23)
  - [ ] Baseline: open LLM zero-shot (plan M2.10) — implemented on
        `feat/M2.10-zero-shot-baseline`, to be merged for MS3. Merging also switches the base model to
        `Qwen/Qwen3.5-2B`; align `OLLAMA_MODEL` (still `qwen2.5:1.5b`) before M3.7/M3.8 so training and
        serving share a base
- [ ] M3.1 W&B integration — plan M3.1.4 (scorer training into W&B) **reinstated and done**
      2026-11-03: notebooks 04/05 and `train_scorer.py` log to project `scriptcue-scorer`
      (decisions.md 2026-11-03)
- [ ] M3.2 trainer: SFT → DPO — **one adapter on the 0.2 / 0.3 / 0.5 composite** of observed
      engagement (decisions.md 2026-11-03; replaces shares-only). QLoRA only if a run actually
      runs out of memory, not by default
- [x] M3.3 Vertex AI serverless training — one reproducible run is the bar; **multi-GPU `accelerate`
      demo dropped** (the plan marks it optional). 2026-11-04: job `scorer-full-69e9ca4` trained the
      final scorer on CPU in about 22 min → `gs://scriptcue-ac215/scorer/v1-vertex/`, W&B run
      `9y828ihj`; metrics match the local run (README "Cloud training", decisions.md 2026-11-04)
  - [x] Screenshots of the W&B run — 2026-11-08: `docs/ms3/screenshots/wandb_run_overview.png`
        (hostname shows the Vertex training worker) and `wandb_run_config_summary.png`, in the README
  - [ ] Screenshot of the Vertex custom job page (optional; the W&B hostname already shows Vertex)
- [ ] M3.4 evaluator — **80 briefs, not 200** (200 × 3 systems × 184 s ≈ 30 h on the dev VM). Primary:
      format metrics + Gemini **pairwise** win rate with randomised order. The 1–5 scales are dropped.
      Scorer mean score is secondary and must be reported next to a CTA-removed control
- [ ] ~~M3.5 (optional) GRPO~~ — **cut** (decisions.md 2026-10-23). A contentless share-bait script
      beats 93.9% of real test videos; the measurement is the deliverable, not a GRPO run
- [x] M3.6 Vertex AI Pipelines — DAG over the cheap stages + one training component, for the run
      screenshot. Must **not** become the only way to launch training. 2026-11-07: `src/workflow/`,
      preprocess → train scorer → evaluate gate (test `rand_pair` ≥ 0.55, `wc_pair` ≥ 0.5); runs write
      `processed/<run_tag>/` and `scorer/<run_tag>/` (`PROCESSED_VERSION`), never v1. Run
      `scriptcue-scorer-pipeline-20261106230351`: 32 min, gate passed, metrics equal the custom job,
      W&B `6hg9mkwt` (README "Vertex AI pipeline"). `make pipeline` and the custom job still work alone
  - [x] Screenshot of the pipeline run — 2026-11-12: `docs/ms3/screenshots/vertex_pipeline_run.png`, in the README
- [x] M3.7 model_server — **primary: quantised model on Cloud Run CPU** (builds on `MODEL_MODE=local`).
      Cloud Run GPU + vLLM is a stretch goal; if it lands, the cold-start / cost comparison becomes the
      M3.11 trade-off slide. 2026-11-10: `src/model_server/` (Ollama + `qwen3.5:2b-q4_K_M` baked in),
      private Cloud Run service `scriptcue-model` (4 vCPU, ~10 tok/s, `make deploy-model`);
      api_service `MODEL_MODE=remote`. Measurements in experiments.md §5, decisions.md 2026-11-10
  - [ ] Move `scriptcue-model` to one L4 GPU — the Cloud Run L4 quota was **denied** 2026-11-10.
        For MS4: re-request it with a justification, or a Compute Engine GPU VM (L4 quota 1)
  - [x] CPU serving resized instead — 2026-11-10: 8 vCPU, `num_thread: 8`, 3 candidates, max 2
        instances; deployed (model server revision 00004, API `a64bf21`), `make test-deployed` 9/9,
        60–100 s per brief end to end vs 93–188 s (experiments.md §5, decisions.md 2026-11-10)
- [ ] M3.8 api_service upgrade & deploy — `/v1/generate` generates **3 candidates on CPU and returns
      them ranked; 5 → best 3 on a GPU** (`serving.n_candidates` / `n_variants`, decisions.md 2026-11-10). Keep showing the three
      percentiles and the weights
  - [x] `GET /v1/models` and `POST /v1/score` — 2026-11-10: schemas in `shared/schemas.py`, `/v1/score`
        gives the same score as `/v1/generate` for a script, 503 without a scorer; error codes in
        `/docs`; tests `tests/unit/test_api_models_score.py`; `src/api_service/README.md`
  - [x] Cost guard on the public API — 2026-11-10: `/v1/generate` limited to 10 per client IP per
        minute (429), `src/api_service/rate_limit.py`, `tests/unit/test_rate_limit.py`, decisions.md 2026-11-10
  - [x] Deploy `scriptcue-api` on Cloud Run (public) calling the private model service — 2026-11-10:
        https://scriptcue-api-389187412016.us-central1.run.app, `make test-deployed` 6/6
  - [x] Frontend on Cloud Run (`scriptcue-web`, `make push-web deploy-web`) — 2026-11-10:
        https://scriptcue-web-389187412016.us-central1.run.app, `make test-deployed` 9/9 (incl. CORS from
        both frontend URLs); one generate from the page in `docs/ms3/screenshots/web_generated_script.jpg`
        (188 s on CPU)
- [x] M3.9 Monitoring — 2026-11-10: one JSON log line per `/v1/*` request
      (`src/api_service/request_log.py`, `tests/unit/test_request_log.py`), 8 log-based metrics and a
      12-tile dashboard "ScriptCue serving" created on GCP from `config/monitoring/`
      (`make monitoring-setup`), `docs/monitoring.md`. Screenshots 2026-11-11:
      `docs/ms3/screenshots/monitoring_dashboard.jpg`, `docs/ms3/screenshots/monitoring_logs.jpg`
- [ ] M3.10 API tests
  - [x] TA request: coverage of the critical paths — 2026-11-04: `make coverage`; preprocess 65% → 99%,
        `train_scorer.py` 34% → 95%, `score.py` 74% → 94%, `tracking.py` 57% → 100%
        (`tests/integration/test_pipeline_stages.py`, `tests/unit/test_scorer_helpers.py`). Not covered:
        real MiniLM encoding in `embed.py` (66%; torch is not in the root environment)
  - [x] API tests for the serving work — 2026-11-10: `/v1/models` and `/v1/score`
        (`tests/unit/test_api_models_score.py`), the remote model client with tokens, retries and
        timeouts (`test_model_client_remote.py`), the rate limit (`test_rate_limit.py`), the request log
        and startup warm-up (`test_request_log.py`); `tests/deployed/test_deployed.py` against the live
        services (`make test-deployed`, 9/9)
- [ ] M3.11 Docs, screenshots, `milestone3` branch, slides — the reward probe (experiments.md §4) is a
      slide: we measured our own reward model and dropped a planned method because of it
  - [x] Serving docs — 2026-11-10: `docs/deploy.md` (build, deploy, roll back, cost, failures),
        README MS3 rows 2 / 4 / 5 and "Serving on Cloud Run"
  - [x] Screenshot of `curl` against the live API — 2026-11-11: `docs/ms3/screenshots/api_curl.jpg`
        (`/health` with the model ready, then one `/v1/generate` returning scored variants)
  - [x] Screenshot of the live OpenAPI docs (`/docs`) — 2026-11-11: `docs/ms3/screenshots/api_docs.jpg`
  - [x] Screenshot of the three Cloud Run services — 2026-11-11: `docs/ms3/screenshots/cloud_run_services.jpg`

## Milestone 4 — Design & development (due 12/1)

- [x] M4.1 Design doc — 2026-11-27: `docs/design/design_doc.md` (UI from the MS1 wireframe to the M4.2
      redesign, user flow with screenshots, loading / error / empty states, solution and technical
      architecture, design patterns, data flow, sequence diagram, API contract, code organization, known
      gaps). Diagrams are Mermaid in the file, PNG exports in `docs/design/img/diagrams/`
- [x] M4.2 Frontend — 2026-11-27: redesign per `docs/ms4/frontend_redesign.md` (plan
      `docs/ms4/frontend_redesign_plan.md`) on Tailwind + shadcn/ui + Paper Shaders; 69 Vitest tests
      (`src/frontend/tests/`), ESLint + Prettier; screenshots of every state in `docs/ms4/screenshots/`
- [x] M4.4 One-command local start — in place since M2.13 (2026-10-19), checked 2026-12-02: `make app`
      (compose profile `app`) starts the frontend on http://localhost:3000 and the API on
      http://localhost:9000 (OpenAPI at `/docs`). It copies `.env.example` to `.env` on first run and
      defaults to `MODEL_MODE=mock`, so it starts with no credentials and no manual config; the `local`
      (host Ollama) and `remote` (Cloud Run model) modes are in the README "App" section
- [x] M4.5 CI (GitHub Actions) — 2026-11-30 (PR #51): one workflow per component in `.github/workflows/`
      (`api.yml`, `pipeline.yml`, `model_server.yml`, `frontend.yml`), each started only by changes to
      its own paths, plus `system.yml` on every pull request and on pushes to `main` / `milestone4`.
      Lint, tests and image builds (never pushed); all five green on `main` at `f3a87f7`.
      Triggers, jobs and what fails a run: `docs/testing.md` §5
- [x] M4.6 Tests (coverage ≥ 50%) — 2026-11-30 (PR #51): unit, integration, 70 Vitest and 11 system
      tests (`tests/system/`, `make system-test`: the app in docker compose, driven over HTTP and in
      headless Chromium). Coverage in CI on `f3a87f7`: `api_service` 99% (`api.yml`), pipeline
      packages 71% (`pipeline.yml`), both with `--cov-fail-under=50`, shown in each run's job summary
      and attached as the `coverage-api` / `coverage-pipeline` artifacts
- [ ] M4.7 Testing doc, `milestone4` branch, slides
  - [x] Testing doc — 2026-11-30 (PR #49): `docs/testing.md` (strategy, tools, coverage, how to run
        each layer by hand, CI)
  - [ ] `milestone4` branch from `main`, full commit hash on Canvas
  - [ ] Slides
- [ ] **M4 model track: SFT → DPO** (Kaiyuan; carries over M2.8 preference_builder and M3.2 trainer).
      2026-11-28: trained and evaluated; **SFT ships, DPO is a negative result** (experiments.md §12,
      decisions.md 2026-11-28). Serving the SFT model is the open item (last box).
      Plan, pair recipe and success criteria: `docs/ms4/dpo_plan.md`; decisions.md 2026-11-25.
      Base `Qwen/Qwen3.5-2B`, LoRA on Colab A100, observed labels only (no scorer in training).
      Not one of the four MS4 requirements and must not hold them up
  - [x] Step 0: smoke test + export gate (50 LoRA steps → merge → GGUF q4_K_M → Ollama with the
        `Script` schema; chat template and linear-attention checks) — 2026-11-27: passed on the 4th run
        (`runs/step0-20261127a`, `87dfca7`), 20/20 valid, 125 vs 119 tok/s for the official tag
  - [x] `src/preference_builder/` → `prefs/v1/` (arm A pairs, arm B chosen rows), manifest, stats, unit tests
        — 2026-11-25: built on briefs/v1, arm A 1,001 / 79 / 59 pairs, arm B 1,820 chosen rows, SFT
        4,549 / 555 rows, 80 eval briefs; `make prefs`; published to `gs://scriptcue-ac215/prefs/v1/`
        by notebook 06
  - [x] Trainer and evaluation code (`src/trainer/`, `config/train_{sft,dpo}.yaml`) and the Colab
        notebooks `notebooks/06_dpo_step0_gate.ipynb`, `notebooks/07_sft_dpo_colab.ipynb` — 2026-11-25;
        smoke-tested on CPU with a tiny random model of the real class; run on the 2B in notebooks 06 / 07
  - [x] SFT (loss on the whole target, LR 1e-4, 2 epochs) → `models/sft/sft-20261128-0334-87dfca7/`,
        W&B `scriptcue-generator` — 2026-11-28
  - [x] SFT samples for arm B (1,704); DPO arms A / B × β {0.05, 0.1, 0.3} → `models/dpo/`, W&B —
        2026-11-28; **negative result**: the pair accuracy is a shot/voiceover-mismatch shortcut and
        generation broke (likelihood displacement)
  - [x] Evaluation: held-out reward accuracy + swapped-prompt control (val, then test once, for
        `dpo-A-b0.05`); zero-shot / SFT / DPO generation table on 80 test briefs; shot control
        (notebook 07 §9) — 2026-11-28
  - [x] Export GGUF and write-up — 2026-11-28: SFT →
        `gs://scriptcue-ac215/models/export/export-20261128-1938-87dfca7/` (`model-q4_K_M.gguf` +
        `Modelfile`), 98.75% valid through Ollama; `docs/experiments.md` §12
  - [x] Serve the SFT model: model_server builds from that GGUF (`ollama create`) instead of
        `ollama pull`, `serving.model` → its tag, api_service switches to prompt v2
        (`shared.prompt_template`) and copies each scene's voiceover into `on_screen_text` after
        scoring — 2026-11-28 (Krystal, PR #48): `serving.model_gguf` + `make model-files`,
        `serving.prompt_version` (v1 kept for rollback), `/v1/score` ignores the copied captions.
        Local run on a Mac CPU: 3/3 valid JSON, 1 dropped by the content filter (profanity),
        30 s per brief at 14 tok/s
  - [ ] Switch Cloud Run to the SFT model: measure speed on Cloud Run CPU (experiments.md §5),
        then `make push-model deploy-model push-api deploy-api`

## Milestone 5 — Deployment & final delivery (due 12/15 22:00 ET, Showcase 12/14)

> **Dates and scope** come from the course Milestone 5 page (checked 2026-12-06). The plan's dates
> (due 12/11, Showcase 12/10) are out of date. Grading: repository 10%, video 50%, blog 30%,
> group flair 5%, peer evaluation 5%. The sub-items below are the course page's requirements.

- [ ] M5.1 Pulumi IaC — a plan step; the course page does not require Pulumi. Not done: the
      cluster and Cloud Run are created by `gcloud` in Makefile targets instead (decisions 2026-12-06)
- [x] M5.2 Kubernetes deployment — deploy the app to a Kubernetes cluster — 2026-12-08: web + API on
      GKE Autopilot behind one Ingress at http://34.8.220.108 (`k8s/`, PR #55), deployed on every merge
      by `deploy.yml` (PR #58); a real generate there returned 200 with 3 scored variants. Plan
      (decisions 2026-12-06): the model server stays on private Cloud Run, billed per request, and
      joins the cluster as a private ClusterIP service for the Showcase, after one rehearsal (not done
      yet). The Cloud Run model server stays deployed as the fallback. 2026-12-09: https at
      https://scriptcue.duckdns.org (free DuckDNS name, Google-managed certificate, `k8s.domain`)
- [x] M5.3 Scaling demo — scale the replicas up and down by hand; document the commands, with
      screenshots or logs of the scaling — 2026-12-08: on GKE, 16 clients on `/v1/score`
      (`make k8s-load`): 1 pod 4.5 req/s, median 3.5 s; 5 pods by hand (`make k8s-scale`) 12.2 req/s,
      median 1.1 s. Plus an autoscaler (`k8s/overlays/gke/hpa.yaml`, 1–5 pods at 60% CPU): 1 → 5
      pods in 2 min under load, back to 1 2.5 min after it. Commands, logs, chart: `docs/ms5/scaling/`
- [x] M5.4 CI/CD (coverage ≥ 70%) — 2026-12-09, Frank (CD), Nate (k8s CI, system CI cache, CD
      page wait); `docs/testing.md` section 5, `docs/deploy.md` "Continuous deployment"
  - [x] Unit tests in every container and integration tests over the API on every pull request —
        one workflow per component (`api`, `pipeline`, `frontend`, `model_server`, `k8s`), plus
        `system.yml` on every PR; `model_server` has a smoke test, not unit tests
  - [x] Deploy to the cluster on merge to `main` — 2026-12-08: `deploy.yml` (PRs #58, #61):
        `ci-gate` waits for the commit's CI runs (branch protection is not enforced on a private
        repository of a free account), builds only the changed images, rolls out to GKE, runs
        `tests/deployed` against the Ingress and rolls back on failure. Keyless login: Workload
        Identity Federation (pool `github`, provider `github-repo`, only this repository) as
        `github-deployer`. First rollout 2026-12-08 (`3e61e42`): new API pod, scorer `v1-vertex`
        loaded, no rollback
  - [x] Line coverage ≥ 70% for API and backend code, enforced in CI — `--cov-fail-under=70` in
        `api.yml` and `pipeline.yml` (2026-12-06); `api_service` 99%, pipeline packages 71%
  - [x] Document which functions and modules lack tests — `docs/testing.md` section 3, "What is
        not tested, and why": the GPU training scripts and one-off research scripts, each with
        what checks it instead
- [x] M5.5 Auto-retrain & gate — 2026-12-10, Krystal (PR #56); `docs/retrain.md`
  - [x] Preprocess, training and evaluation in one pipeline — in place since M3.6 (Vertex AI
        pipeline; gate: test `rand_pair` ≥ 0.55 and `wc_pair` ≥ 0.5)
  - [x] Retrain and deploy automatically when the data or the code changes, deploying only a model
        that passes the gate — `.github/workflows/retrain.yml`: new `data/raw/*.dvc` or training
        code on `main` runs the pipeline; a pass copies the run to `scorer/production/` and
        restarts the API on Cloud Run and GKE. First automatic run `pipeline-20261210-015706`
        (`8bf6d16`): test `rand_pair` 0.612, `wc_pair` 0.602, promoted; the live API reports
        `scorer: production`
  - [x] Document the metrics and thresholds — README "Retraining the scorer", `docs/retrain.md`
- [x] M5.6 Final README — 2026-12-10: README rewritten for the final submission: MS5
      deliverables, how it works, prerequisites, setup, deployment (CD, first-time setup, by
      hand, retraining, teardown), usage with a real API response, testing, known issues and
      limitations; earlier milestones under "Milestone history". `main` is the submitted branch
- [x] M5.7 6-min video — MP4, at least 720p: problem and solution, technical architecture and key
      components, live demo, challenges and how we solved them — 2026-12-13:
      `ScriptCue_MS5_presentation.mp4` (5:40, 1080p) in the release `ms5-video`
- [x] M5.8 Blog — 600–800 words for a general audience (problem, solution, technical
      approach, impact), with visuals or diagrams. This term it goes on the course's projects site
      (one pull request to Harvard-IACS/AC215-Projects), not Medium — 2026-12-13: written,
      `docs/ms5/blog/` (PRs #65, #66), passes the site's check. Published: pull request
      Harvard-IACS/AC215-Projects#10 merged by staff, live at
      https://harvard-iacs.github.io/AC215-Projects/projects/ac215-fall-2026/scriptcue/
- [x] M5.9 Showcase prep — 12/14, a one-hour booth slot. The app must be fully working on GCP at a
      public URL, with a QR code that links to it. Billing moved to the Billing Account for
      Education on 2026-12-09 (the free-trial credit expired), so the app stays up. Checked
      2026-12-15: https://scriptcue.duckdns.org serves the page, `/health` reports the model ready
      and scorer `production`
- [ ] M5.10 Submission — repository link, video (MP4), blog link and the self and peer review forms
      through the course portal by 12/15 22:00 ET; no late submissions; steps in
      [docs/ms5/submission.md](ms5/submission.md). Ready 2026-12-15: the repository and the
      `ms5-video` release open without signing in, the blog is published, and every workflow passes
      on `main`. Left: the Canvas entry (commit hash of `main`, video link, blog link) and each
      member's peer review
