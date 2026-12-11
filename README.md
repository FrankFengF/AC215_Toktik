# ScriptCue

**Engagement-guided short-form video script generation**: AC215 Fall 2026 team project
(Frank Feng, Kaiyuan Huang, Nate Hu, Krystal Qiu).

A user describes a campaign in one sentence: product, audience, tone, length and the metric to
optimize (likes, comments or shares). ScriptCue writes three short-video scripts with an open LLM
(hook, storyboard scenes with voiceover and on-screen text, call to action, hashtags), scores each
one with an engagement model trained on 8,919 real TikTok videos, and returns them best first.

**Live app:** https://scriptcue.duckdns.org (GKE). API docs: https://scriptcue.duckdns.org/docs.
One generation takes 1–2 minutes, because the model runs on CPU (see [Known issues](#known-issues-and-limitations)).

## Contents

- [Milestone 5 deliverables](#milestone-5-deliverables)
- [How it works](#how-it-works)
- [Repository layout](#repository-layout)
- [Prerequisites](#prerequisites)
- [Setup](#setup)
- [Deployment](#deployment)
- [Usage and examples](#usage-and-examples)
- [Testing and CI/CD](#testing-and-cicd)
- [Known issues and limitations](#known-issues-and-limitations)
- [Technical reference](#technical-reference): data versioning, data pipeline, app, cloud training,
  Vertex AI pipeline, Cloud Run serving, Kubernetes
- [Milestone history](#milestone-history) (MS2–MS4 deliverables) and [References](#references)

## Milestone 5 deliverables

| MS5 requirement | Where |
|---|---|
| Kubernetes deployment (GKE) | [Deployment](#deployment), [k8s/](k8s/), [docs/deploy.md](docs/deploy.md) "Kubernetes on GKE"; live at https://scriptcue.duckdns.org |
| Scaling demo: scale the API up and down, with logs | [docs/ms5/scaling/](docs/ms5/scaling/) (commands, logs, chart): 1 pod 4.5 req/s → 5 pods 12.2 req/s, plus an autoscaler (1–5 pods) |
| CI: unit and integration tests in every component on every pull request | [.github/workflows/](.github/workflows/), [docs/testing.md](docs/testing.md) §5 |
| CD: deploy to the cluster on every merge to `main` | [.github/workflows/deploy.yml](.github/workflows/deploy.yml): CI gate → build → roll out → smoke test → roll back on failure; [docs/deploy.md](docs/deploy.md) "Continuous deployment" |
| Line coverage ≥ 70%, enforced in CI; untested code documented | `--cov-fail-under=70` in `api.yml` and `pipeline.yml` (API 99%, pipeline 71%); [docs/testing.md](docs/testing.md) §3 "What is not tested, and why" |
| ML workflow: retrain on new data or code, deploy only a model that passes the gate | [.github/workflows/retrain.yml](.github/workflows/retrain.yml), [docs/retrain.md](docs/retrain.md); thresholds below in [Deployment](#retraining-the-scorer) |
| README: prerequisites, setup, deployment, usage, known issues | This file |

## How it works

```
                        GKE Autopilot (namespace scriptcue)
browser ──> Ingress (https://scriptcue.duckdns.org, static IP 34.8.220.108)
              ├── /           ──> web          nginx + React app
              └── /v1, /docs  ──> api-service  FastAPI + engagement scorer, 1–5 pods (autoscaler)
                                     │  ID token (Workload Identity)
                                     ▼
                              scriptcue-model  private Cloud Run: Ollama, Qwen3.5-2B 4-bit, 8 vCPU

Cloud Storage gs://scriptcue-ac215   data (DVC), scorer models (scorer/production/ is served)
Vertex AI Pipelines                  preprocess → train scorer (W&B) → evaluate gate
Artifact Registry                    one image per component, tagged with the git commit
GitHub Actions                       CI on every PR; deploy.yml and retrain.yml on main
```

| Component | What it does | Code |
|---|---|---|
| Data pipeline | Hugging Face TikTok metadata (57,960 rows, pinned revision) → 34,525 cleaned videos → 8,919 with transcripts, versioned with DVC | [src/data_ingestion/](src/data_ingestion/), [src/preprocess/](src/preprocess/) |
| Engagement scorer | TF-IDF + frozen MiniLM embeddings → ridge regression; predicts likes, comments and shares per view relative to the creator; picks the more engaging of two test videos 61% of the time (chance 50%) | [src/scorer/](src/scorer/) |
| Generator | Qwen3.5-2B (4-bit, Ollama), zero-shot, three candidates per brief, each decoded under the `Script` JSON schema | [src/model_server/](src/model_server/), [src/api_service/model_client.py](src/api_service/model_client.py) |
| Fine-tuning (research) | 5,890 brief → script pairs (Qwen3-14B on Harvard FASRC), SFT and DPO of Qwen3.5-2B; not served, see [Known issues](#known-issues-and-limitations) | [src/brief_builder/](src/brief_builder/), [src/preference_builder/](src/preference_builder/), [src/trainer/](src/trainer/) |
| API | `POST /v1/generate`, `POST /v1/score`, `GET /v1/models`, `GET /health`; content filter, per-IP rate limit, structured request logs | [src/api_service/](src/api_service/) |
| Frontend | One-sentence brief, live progress, three ranked scripts with their scores, history | [src/frontend/](src/frontend/) |
| ML workflow | Vertex AI pipeline with a quality gate, run automatically on new data or code | [src/workflow/](src/workflow/), [docs/retrain.md](docs/retrain.md) |

Design document (UI flow, architecture, data flow, sequence diagram, API contract):
[docs/design/design_doc.md](docs/design/design_doc.md). Every non-obvious choice is dated in
[docs/decisions.md](docs/decisions.md); experiments and results in [docs/experiments.md](docs/experiments.md).

## Repository layout

```
config/pipeline.yaml   one config for every stage: thresholds, model names, serving sizes, gate
src/shared/            schemas (Brief / Script / ...), io_utils, manifest, content filter
src/<component>/       one container per stage or service (Dockerfile + pyproject.toml + uv.lock)
src/workflow/          Vertex AI pipeline definition; compiles and submits, not a container
src/model_server/      Ollama image with the model baked in, deployed as a private Cloud Run service
k8s/                   Kubernetes manifests (kustomize): base/, overlays/kind (local), overlays/gke
config/monitoring/     log-based metrics and the Cloud Monitoring dashboard
.github/workflows/     CI per component, system tests, k8s checks, deploy.yml (CD), retrain.yml
tests/                 unit / integration / system; deployed/ = smoke tests against the live app
notebooks/             EDA, Colab training notebooks (SFT / DPO)
docs/                  setup, deploy, testing, retrain, monitoring, decisions, experiments,
                       per-milestone evidence (docs/ms2 … docs/ms5)
```

## Prerequisites

**To run it locally**

- Git, Docker with Compose v2, GNU Make (on Windows: WSL 2 or Git Bash)
- [uv](https://docs.astral.sh/uv/) (installs Python 3.11 for you)
- Optional: Node.js 24 (frontend dev server and tests), [Ollama](https://ollama.com) (a real model
  on your machine, `MODEL_MODE=local`), kind + kubectl (the Kubernetes manifests locally)

**To deploy or train in the cloud**

- Google Cloud SDK (`gcloud`) with `kubectl` and `gke-gcloud-auth-plugin`
  (`gcloud components install kubectl gke-gcloud-auth-plugin`)
- Access to GCP project `scriptcue-ac215`: Editor for deploys, Owner for the one-time IAM targets
  (`make deploy-setup`, `make k8s-iam`, `make cd-setup`). Team onboarding: [docs/setup.md](docs/setup.md)
- An amd64 machine to build the model and API images (the shared VM `scriptcue-dev`; Apple
  silicon builds them slowly under emulation). The CD workflow builds them on GitHub's runners
- A W&B API key in Secret Manager (`wandb-api-key`) for training runs
- ApacheBench (`ab`) for the load test of the scaling demo; it ships with macOS

## Setup

```bash
git clone https://github.com/FrankFengF/AC215_Toktik.git && cd AC215_Toktik
cp .env.example .env          # defaults: local storage, mock generator
uv sync                       # Python dev environment
uv run pytest -q              # unit and integration tests, about a minute
```

Get the data and the served scorer without re-running the pipeline (laptop: run
`gcloud auth application-default login` once first):

```bash
uv run dvc pull data/raw/sample.dvc data/processed/sample.dvc   # small sample, for tests
uv run dvc pull                                                 # everything tracked (v1 + sample)
```

Or rebuild them: `make pipeline-sample` (500 rows, a few minutes) or `make pipeline` (full v1).
Details: [Data versioning](#data-versioning) and [Data pipeline](#data-pipeline-m25m26-m29).

## Deployment

### Automatic: every merge to `main`

Nothing to run by hand. [.github/workflows/deploy.yml](.github/workflows/deploy.yml):

1. **CI gate**: waits until every CI workflow of the same commit has passed.
2. **Build**: rebuilds only the images whose code changed (API, web, model server), tagged with
   the commit, and pushes them to Artifact Registry.
3. **Roll out**: renders `k8s/overlays/gke` with the new tags and runs `kubectl apply -k`, then
   waits for the rollout.
4. **Smoke test**: `tests/deployed/` against the live address (page, `/health`, scorer loaded,
   model ready).
5. **Roll back** to the previous revision of every deployment it changed, if any step fails.

Login is keyless (Workload Identity Federation, only this repository). The run summary lists
the images, the revision and the address. *Actions > deploy > Run workflow* runs it by hand.

### First-time setup of a new project

In this order (each step is idempotent; details in [docs/deploy.md](docs/deploy.md)):

```bash
make push-model push-api GIT_COMMIT=$(git rev-parse --short HEAD)  # amd64 machine
make deploy-model          # private model server on Cloud Run
make deploy-setup          # service accounts and IAM (owner, once)
make k8s-cluster           # GKE Autopilot cluster + static IP, about 10 minutes
make k8s-iam               # image pulls + Workload Identity for the pods (owner, once)
make k8s-push-web k8s-deploy
make cd-setup              # GitHub Actions deploy account + keyless login (owner, once)
make monitoring-setup      # log-based metrics + dashboard (docs/monitoring.md)
```

Then add the two values `make cd-setup` prints as GitHub repository variables
(`GCP_WIF_PROVIDER`, `GCP_DEPLOY_SA`). From then on, merges deploy themselves.

### By hand

```bash
make push-api k8s-push-web k8s-deploy   # build this commit's images, apply k8s/
make k8s-status                         # pods, services, ingress, autoscaler
make k8s-scale N=5                      # scale the API by hand; N=1 to go back
make k8s-load C=16 T=120                # load /v1/score and watch the autoscaler
make test-deployed                      # smoke tests against the live services
make kind-up kind-deploy                # the same manifests on a local kind cluster
```

Rollback: re-run *deploy* on an older commit, or `kubectl rollout undo deployment/api-service -n scriptcue`.
The public Cloud Run copy of the app (`make deploy`, [Serving on Cloud Run](#serving-on-cloud-run-m37m39))
still works and shares the model server.

### Retraining the scorer

[.github/workflows/retrain.yml](.github/workflows/retrain.yml) runs the Vertex AI pipeline
(preprocess → train scorer → evaluate gate) when new raw data (`data/raw/*.dvc`) or training
code reaches `main`. Only a scorer that passes the gate is copied to `scorer/production/`, and
then the API on GKE and Cloud Run restarts to load it.

| Gate check (test split) | Threshold |
|---|---|
| `rand_pair`: share of random video pairs ranked correctly | ≥ 0.55 (chance is 0.50) |
| `wc_pair`: the same, within one creator | ≥ 0.50 |
| No regression | `rand_pair` ≥ served scorer − 0.02 |

The latest automatic run (`pipeline-20261210-015706`, commit `8bf6d16`) passed the gate with
test `rand_pair` 0.612 and `wc_pair` 0.602 and is the scorer the API serves. Rollback and one-time
setup: [docs/retrain.md](docs/retrain.md).

### Shutting it down

`make k8s-down` deletes the cluster; `gcloud run services delete` removes the Cloud Run services.
The data and models in `gs://scriptcue-ac215` stay.

## Usage and examples

### In the browser

1. Open https://scriptcue.duckdns.org and complete the sentence: *"A 30-second, playful video
   about [product] for [audience], ranked by shares."* Length, tone and metric are menus.
2. Press generate. A card shows progress while three scripts are written and scored (1–2 minutes).
3. Read the best script first: hook, scenes (shot, voiceover, on-screen text), CTA, hashtags,
   and its score with the percentile per metric. Switch between versions A, B and C. If
   something fails, the page says why and offers to retry or edit the brief.
4. Past generations stay in the browser's History tab.

Screenshots of every state: [docs/ms4/screenshots/](docs/ms4/screenshots/), e.g. the
[brief](docs/ms4/screenshots/brief.jpg) and the [script page](docs/ms4/screenshots/script.png).

### Through the API

```bash
API=https://scriptcue.duckdns.org
curl $API/health          # {"status":"ok","model":"qwen3.5:2b-q4_K_M","model_ready":true,"scorer":"production"}
curl $API/v1/models       # model, candidates per brief, scorer metrics, git commit

curl -X POST $API/v1/generate -H "Content-Type: application/json" -d '{
  "product": "Cold brew coffee concentrate",
  "target_audience": "college students during finals",
  "tone": "playful", "length_s": 30, "optimize_for": "shares"}'
```

`tone` is one of `playful`, `informative`, `emotional`, `bold`, `custom` (with `tone_custom`);
`length_s` is 15, 30 or 60; `optimize_for` is `likes`, `comments` or `shares`. A real response
(2026-12-10, 113 s), shortened to the best of the three versions:

```json
{
  "model": "qwen3.5:2b-q4_K_M", "scorer": "production", "candidates": 3, "latency_ms": 112823,
  "variants": [
    {"id": "A",
     "script": {
       "hook": {"start_s": 0.0, "end_s": 2.0,
                "text": "Finals week? Your brain is fried, but your coffee machine isn't getting any less caffeinated."},
       "scenes": [
         {"id": 1, "start_s": 2.0, "end_s": 6.0,
          "shot": "Close-up of a tired student staring at an empty desk with a glass of ice water,",
          "voiceover": "You're ready to study, not just stare,", "on_screen_text": "Study Harder, Not Longer"},
         {"id": 2, "start_s": 6.0, "end_s": 12.0,
          "shot": "Quick montage: mixing the concentrate in a shaker bottle, shaking it vigorously with motion graphics,",
          "voiceover": "This cold brew concentrate is pure energy. Zero chill, zero anxiety,", "on_screen_text": "Mix & Go!"},
         "... scene 3 ..."],
       "cta": {"start_s": 20.0, "end_s": 25.0, "text": "Get yours at the link in bio"},
       "estimated_duration_s": 30.0,
       "hashtags": ["#FreshCoffee", "#FinalsFuel", "#ColdBrewMagic", "#StudyMode", "#StudentLife"]},
     "score": {"score": 0.6697,
               "percentiles": {"likes": 0.4894, "comments": 0.6868, "shares": 0.6901},
               "weights": {"likes": 0.1, "comments": 0.1, "shares": 0.8}}},
    {"id": "B", "...": "score 0.3229"},
    {"id": "C", "...": "score 0.2736"}
  ]
}
```

`score` is the weighted mean of the script's percentiles against the training videos, weighted
toward the metric you chose. To score your own script, send it to `POST /v1/score` as
`{"script": {...}, "optimize_for": "shares"}`. A brief with blocked words gets a 422 that names
the field; more than 10 generations a minute from one IP get a 429. All fields:
https://scriptcue.duckdns.org/docs and [src/api_service/README.md](src/api_service/README.md).

### Locally

```bash
make app        # frontend http://localhost:3000, API http://localhost:9000/docs (mock generator)
make run        # sample pipeline first, then the app with a real (sample) scorer
make down
```

For real scripts locally, install Ollama, run `make local-model`, set `MODEL_MODE=local` in
`.env`, then `make app`. Other modes: [App](#app-m213).

## Testing and CI/CD

| Level | What | Run by hand |
|---|---|---|
| Unit | every component, schemas, config, k8s rendering, workflows | `uv run pytest -q tests/unit` |
| Integration | API end to end with a mock model; pipeline stages on sample data | `make test` |
| System | the app in Docker with a scorer trained on synthetic data | `make system-test` |
| Deployed | smoke tests against the live app (run by CD after every rollout) | `make test-deployed` |
| Frontend | component tests (Vitest) | `cd src/frontend && npm test` |

CI runs one workflow per component on every pull request (`api`, `pipeline`, `frontend`,
`model_server`, `k8s`, `system`); `api.yml` and `pipeline.yml` fail under 70% line coverage.
Strategy, tools, coverage per module and what is deliberately not tested:
[docs/testing.md](docs/testing.md).

## Known issues and limitations

- **Slow generation (1–2 minutes).** GCP denied our GPU quota for Cloud Run (2026-11-10), so the
  model runs on 8 CPUs and writes three scripts in parallel at 5–14 tokens/s. With a GPU, the
  same image runs on one L4 and generates five candidates (`serving.model_server.gpu: 1`).
- **Cold starts.** The model server scales to zero to save money, so the first request after
  idle waits longer while it starts. Warm it with one request before a demo, or deploy it with
  `--min-instances=1` for the day.
- **The scorer is a weak signal.** It ranks 61% of random test pairs correctly (chance 50%), and
  14 fine-tuned encoders did no better. Use it to compare drafts, not to predict views. It also
  rewards share-asking CTA wording (experiments.md §4A).
- **The served generator is not fine-tuned.** SFT produced valid scripts 98.8% of the time but
  less varied ones, so the zero-shot model is served; the SFT model is kept and can be switched
  in (`config/pipeline.yaml` lists the three values). DPO learned a shortcut in our pair
  construction and is a negative result ([docs/experiments.md](docs/experiments.md) §12).
- **No accounts on the GKE address.** Anyone with the link can use it; cost is guarded only by the
  per-IP rate limit (10 generations a minute, counted per pod).
- **The https name depends on DuckDNS**, a free service whose record we set by hand. If it is down
  or the static IP changes, https://scriptcue.duckdns.org stops resolving; plain http on the
  static IP keeps working.
- **The content filter is a word list.** It can refuse legitimate briefs ("safe sex" campaigns)
  and miss paraphrases.
- **History is per browser** (localStorage); there is no server-side storage of briefs or scripts.
- **Data.** One public TikTok sample, mostly English, with engagement measured once per video;
  briefs were written by an LLM from real videos, not by marketers.
- **Model server outside the cluster.** It stays on private Cloud Run, billed per request, instead
  of running in GKE (decisions.md 2026-12-06).
- **W&B projects are team-only** (organization policy); screenshots are in `docs/ms3/screenshots/`.
- **Developer notes:** three integration tests need symlinks and fail on Windows without
  Developer Mode (CI runs on Linux); re-running the scorer changes the `model.joblib` hash even
  when the model is identical ([Data versioning](#data-versioning)).

## Technical reference

Deeper documentation of each part, kept from the milestones that built it.

### Data versioning

Three layers, from coarse to fine:

1. **Versioned directories.** Every stage writes to `<stage>/<version>/` (locally `data/...`,
   in the cloud `gs://scriptcue-ac215/...`). A new version (`v2`, ...) is created only when a
   stage's output changes; adding a downstream stage does not bump upstream versions.
   `STORAGE_MODE=gcs` makes containers read and write the bucket copy directly; after a local
   run, `make upload` copies `data/<stage>/{v1,sample}/` there (never deletes anything).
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
| preprocess | `raw/v1/` | `processed/v1/{videos,modeling}.parquet` | `data/processed/v1.dvc` |
| scorer | `processed/v1/modeling.parquet` | `scorer/v1/{model.joblib,metrics.json}` | `data/scorer/v1.dvc` |
| scorer on Vertex AI (served by the API) | `processed/v1/modeling.parquet` | `scorer/v1-vertex/{model.joblib,metrics.json,manifest.json}` | `data/scorer/v1-vertex.dvc` |
| brief_builder | `processed/v1/modeling.parquet` | `briefs/v1/` | — |
| preference_builder | `briefs/v1/` | `prefs/v1/{sft,armA,armB_chosen,eval_briefs}/` | — |
| trainer (Colab) | `prefs/v1/` | `models/{sft,dpo,export}/<run_id>/` | — |


`prefs/` pairs are labelled on one composite of observed engagement (0.2 likes + 0.3 comments
+ 0.5 shares), not per metric, and never by the scorer. The recipe, counts and the SFT → DPO
plan are in [docs/ms4/dpo_plan.md](docs/ms4/dpo_plan.md) (decisions.md 2026-11-25).

**Sample version.** `make pipeline-sample` runs the same stages on 500 raw rows (`SAMPLE_N=500`,
fixed seed) into `<stage>/sample/` instead of `v1/`. `data/raw/sample.dvc` and
`data/processed/sample.dvc` track the sample inputs (500 raw → 310 processed rows) for tests
and CI. `scorer/sample` is not tracked: it rebuilds in seconds, and `model.joblib` bytes differ
between identical runs, so its hash would change on every re-run.

**Modeling subset.** preprocess keeps all 34,525 videos in `videos.parquet` and also saves
the subset every modeling stage (scorer, brief_builder, preference_builder) uses —
videos with a transcript of ≥ 15 words — as `processed/v1/modeling.parquet` (8,919 rows,
train 7,270 / val 810 / test 839, same columns and creator split). The filter is
`modeling_subset` in `config/pipeline.yaml`, applied by `shared/subset.py:select_modeling_rows`
and recorded in the processed manifest (`extra.modeling_subset`). Stages load the file with
`shared/subset.py:load_modeling_rows`, which refuses a file built with a different
`modeling_subset` than the current config (re-run preprocess after changing it). Notebooks can
simply `pd.read_parquet("data/processed/v1/modeling.parquet")`. See section 8 of the EDA
notebook and `docs/decisions.md` (2026-10-18).

**Getting the data** without re-running the pipeline (on a laptop, run
`gcloud auth application-default login` once first):

```bash
uv sync
uv run dvc pull                       # all tracked data (v1 + sample) into ./data
uv run dvc pull data/raw/sample.dvc data/processed/sample.dvc   # only the small sample
uv run dvc status                     # local data matches the committed .dvc files?
```

Or read the bucket directly without downloading: set `STORAGE_MODE=gcs` in `.env`; every stage
then reads and writes `gs://scriptcue-ac215/<stage>/<version>/`.

**Publishing a new or re-run version** (DVC is already initialised — do **not** run `dvc init`):

```bash
uv run dvc add data/<stage>/<version>   # updates data/<stage>/<version>.dvc
git add data/<stage>/<version>.dvc data/<stage>/.gitignore && git commit
uv run dvc push                         # bytes -> gs://scriptcue-ac215/dvc
make upload                             # same directory -> gs://scriptcue-ac215/<stage>/<version>/
```

Two things to know:

- **Re-running the scorer changes the `model.joblib` bytes even when the model is identical**
  (pickle ordering), so `dvc status` reports `scorer/v1` as modified after every re-run. Compare
  `metrics.json` first; if it is unchanged, restore the tracked copy with
  `uv run dvc checkout --force data/scorer/v1.dvc` instead of committing a new hash.
- **Containers run as root**, so a directory a stage creates for the first time (e.g. a new
  `data/<stage>/`) is owned by root and `dvc add` fails with *Permission denied*. Fix with
  `docker run --rm -v "$PWD/data:/d" python:3.11-slim chown -R "$(id -u):$(id -g)" /d`.

### Data pipeline (M2.5–M2.6, M2.9)

```bash
cp .env.example .env                          # STORAGE_MODE=local writes to ./data
docker compose build
docker compose run --rm data_ingestion        # HF metadata.parquet -> data/raw/v1/
docker compose run --rm preprocess            # -> data/processed/v1/{videos,modeling}.parquet
docker compose run --rm scorer                # -> data/scorer/v1/model.joblib (~2 min)
```

`brief_builder` (M2.7) turns those videos into the `(Brief, Script)` pairs the DPO stage trains
on. It is **not** part of `make pipeline` — the real run makes one Gemini call per video — so it
has its own targets: `make briefs` (Vertex AI Gemini, costs money, needs ADC) and
`make briefs-mock` (deterministic, no credentials). Design, output format and the fidelity
measures that keep it from rewriting the source: [src/brief_builder/README.md](src/brief_builder/README.md).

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
make upload            # copy data/<stage>/{v1,sample}/ to gs://$GCS_BUCKET/ (for STORAGE_MODE=gcs)
make test              # unit and integration tests
make coverage          # the same, with line coverage per file
make lint              # ruff
```

`make pipeline-sample` writes to its own `sample` version and always runs locally, so it never
overwrites the real `v1` data.

### App (M2.13)

```bash
make app     # frontend http://localhost:3000, API http://localhost:9000 (docs at /docs)
make down    # stop it
make run     # pipeline-sample, then app scored by data/scorer/sample/ (SCORER_VERSION=sample)
```

The frontend (`src/frontend/`, React + Vite + TypeScript, served by nginx) posts a `Brief` to
`api_service` (`src/api_service/`, FastAPI), which returns three script variants, scored by the
M2.9 scorer when `data/scorer/v1/model.joblib` exists (`make pipeline` builds it) and sorted best
first. The generator is chosen by `MODEL_MODE` in `.env`: `mock` (default; sample output filled
from templates, labelled as such in the UI) or `local` (the served model, `serving.model`, on
Ollama on your machine: install Ollama, `make local-model`, then set `MODEL_MODE=local` and
`make app`), or `remote` (the model server on Cloud Run, next section).
Design, screenshots and the changes from the MS1 mock: [docs/ms2/app_design.md](docs/ms2/app_design.md).

**M4.2 redesign:** the brief is one sentence you complete ("A 30-second, playful video about … for …,
ranked by shares."), with a grain gradient behind it; while a script is written, a grain card is the
only thing moving, and when it is done the card freezes into the cover for the hook. Built with
Tailwind CSS, shadcn/ui and Paper Shaders. Design: [docs/ms4/frontend_redesign.md](docs/ms4/frontend_redesign.md);
code map: [src/frontend/README.md](src/frontend/README.md); screenshots of every state:
[docs/ms4/screenshots/](docs/ms4/screenshots/), e.g. [the script page](docs/ms4/screenshots/script.png).


### Cloud training (M3.3)

The final scorer also trains as a Vertex AI custom job, tracked in W&B. The job reads
`gs://scriptcue-ac215/processed/v1/`, writes `gs://scriptcue-ac215/scorer/v1-vertex/`, and
leaves `scorer/v1/` untouched. CPU only: about 24 minutes from submit to finish on
`n1-standard-4`, 22 of them training.

Recorded run: job `scorer-full-69e9ca4` at commit `69e9ca4`, W&B run
[`9y828ihj`](https://forge.coreweave.com/wandb/krystalqjx-harvard-university/scriptcue-scorer/runs/9y828ihj) in project [`scriptcue-scorer`](https://forge.coreweave.com/wandb/krystalqjx-harvard-university/scriptcue-scorer)
(team-only: the organization does not allow public W&B projects; screenshots below).

![W&B run 9y828ihj: finished on a Vertex AI training worker (hostname cmle-training-...)](docs/ms3/screenshots/wandb_run_overview.png)

![W&B run 9y828ihj: config (data version, git commit, row counts) and summary metrics](docs/ms3/screenshots/wandb_run_config_summary.png)

| Composite accuracy | val | test |
|---|---|---|
| `rand_pair`, Vertex | 0.6261 [0.6015, 0.6499] | 0.6119 [0.5901, 0.6357] |
| `rand_pair`, local run ([scorer README](src/scorer/README.md)) | 0.626 | 0.612 |
| `wc_pair`, Vertex | 0.5203 [0.4682, 0.5705] | 0.6017 [0.5225, 0.6497] |
| `wc_pair`, local run | 0.520 | 0.602 |

To reproduce it, once (the key is typed, so it stays out of the repo and the shell history):

```bash
gcloud secrets create wandb-api-key --replication-policy=automatic --project=scriptcue-ac215
read -s WB_KEY && printf '%s' "$WB_KEY" | \
  gcloud secrets versions add wandb-api-key --data-file=- --project=scriptcue-ac215; unset WB_KEY
```

Then build on an amd64 machine such as `scriptcue-dev`, from the repo root, and submit:

```bash
export TAG=$(git rev-parse --short HEAD)
export IMAGE=us-central1-docker.pkg.dev/scriptcue-ac215/scriptcue/scorer:$TAG
docker build -f src/scorer/Dockerfile -t scorer-base:$TAG src
docker build -f src/with-config.Dockerfile --build-arg BASE_IMAGE=scorer-base:$TAG -t $IMAGE config
gcloud auth configure-docker us-central1-docker.pkg.dev --quiet
docker push $IMAGE
# Set imageUri and GIT_COMMIT in config/vertex_scorer.yaml to this image and commit, then:
gcloud ai custom-jobs create --project=scriptcue-ac215 --region=us-central1 \
  --display-name=scorer-full-$TAG --config=config/vertex_scorer.yaml
```

- **Status and logs:** Vertex AI > Training > Custom jobs in the console, region `us-central1`.
- **Check the result:** `gcloud storage ls -l gs://scriptcue-ac215/scorer/v1-vertex/`, then compare
  `metrics.json` with the table above.
- **Tracking:** a run with no W&B link in its logs went untracked, because tracking never stops
  training. Check for the link, not only for a successful job.
- **Using this model:** set `SCORER_VERSION=v1-vertex` on `api_service`.


### Vertex AI pipeline (M3.6)

One Vertex AI Pipelines (KFP v2) run chains three steps:

```
preprocess  ->  train scorer (W&B)  ->  evaluate gate
```

- **preprocess** and **train scorer** run their existing images, reading and writing
  `gs://scriptcue-ac215/`. Each run writes its own `processed/<run_tag>/` and
  `scorer/<run_tag>/` (`PROCESSED_VERSION` / `SCORER_VERSION`), so `processed/v1/` and
  `scorer/v1/` are never overwritten.
- **evaluate gate** reads `scorer/<run_tag>/metrics.json`, shows val/test `rand_pair` and
  `wc_pair` in the run's Metrics panel, and fails the run when test `rand_pair` < 0.55, test
  `wc_pair` < 0.5, or test `rand_pair` is more than 0.02 below the served scorer
  (thresholds in `config/pipeline.yaml` `retrain:`).
- **Automated (M5.5):** `.github/workflows/retrain.yml` runs this pipeline when new data or
  training code reaches `main`, and deploys the scorer to the API only when the gate passes:
  [docs/retrain.md](docs/retrain.md).
- It starts from `raw/<version>/` already in the bucket (pinned and tracked by DVC), not
  from Hugging Face.
- It is one way to train, not the only one: `make pipeline` and the custom job above still
  work on their own.

Build both images on an amd64 machine such as `scriptcue-dev`, at the commit you will
run from:

```bash
export TAG=$(git rev-parse --short HEAD)
export AR=us-central1-docker.pkg.dev/scriptcue-ac215/scriptcue
gcloud auth configure-docker us-central1-docker.pkg.dev --quiet
for s in preprocess scorer; do
  docker build -f src/$s/Dockerfile -t $s-base:$TAG src
  docker build -f src/with-config.Dockerfile --build-arg BASE_IMAGE=$s-base:$TAG -t $AR/$s:$TAG config
  docker push $AR/$s:$TAG
done
```

Then submit from the same commit (any machine with `gcloud auth application-default login`):

```bash
make vertex-pipeline-sample   # 500 rows from raw/sample/, no floor: a few minutes
make vertex-pipeline          # raw/v1/, about 25 minutes, logged to W&B
```

- **Status, graph and logs:** Vertex AI > Pipelines > Runs in the console, region
  `us-central1`. Each step's logs open from its node.
- **Images:** the pipeline uses `preprocess:<short HEAD>` and `scorer:<short HEAD>`; pass
  `ARGS="--image-tag <tag>"` to use other ones.
- **Compile only:** `uv run --project src/workflow python src/workflow/pipeline.py compile`
  writes `scorer_pipeline.yaml`, which can also be uploaded in the console.
- **Tests:** `tests/unit/test_workflow.py` checks the compiled spec, the env var mapping and
  the gate without touching GCP.

Recorded run: `scriptcue-scorer-pipeline-20261106230351` (run tag `pipeline-20261107-040351`),
images `preprocess:0384886` and `scorer:0384886`, 32 minutes from submit to finish, all three
steps succeeded and the gate passed. W&B run [`6hg9mkwt`](https://forge.coreweave.com/wandb/krystalqjx-harvard-university/scriptcue-scorer/runs/6hg9mkwt). The metrics match the custom job above
(trained on `processed/v1/`) to four decimals, on the same 810 val and 839 test rows:

| Selected model, test split | `rand_pair` | `wc_pair` |
|---|---|---|
| Pipeline run | 0.6119 | 0.6017 |
| Custom job `scorer-full-69e9ca4` | 0.6119 | 0.6017 |
| Gate floor | 0.55 | 0.5 |

![Vertex AI Pipelines run scriptcue-scorer-pipeline-20261106230351: preprocess, train scorer and evaluate gate all succeeded; serverless, us-central1, 30 min 28 s](docs/ms3/screenshots/vertex_pipeline_run.png)

To rerun with those images instead of building new ones:
`make vertex-pipeline ARGS="--image-tag 0384886"`.

- **"Output artifacts bucket ... does not belong to project":** the SDK logs this when
  submitting, then submits anyway. Its ownership check needs the Cloud Resource Manager API,
  which this project does not enable; the bucket is the project's own.


### Serving on Cloud Run (M3.7–M3.9)

**Try it:** https://scriptcue-web-389187412016.us-central1.run.app (API:
https://scriptcue-api-389187412016.us-central1.run.app, OpenAPI docs at
[`/docs`](https://scriptcue-api-389187412016.us-central1.run.app/docs)).

```
browser ──> scriptcue-web    public   nginx + the React app
   └──────> scriptcue-api    public   FastAPI + the production scorer (read from GCS)
               └──> scriptcue-model   private  Ollama, qwen3.5:2b-q4_K_M weights in the image
```

**CPU only for now.** The model server runs on Cloud Run CPU (8 vCPU), so a brief takes 1–1.5
min. No GPU: the Cloud Run L4 quota request was denied on 2026-11-10. With a GPU, the same image runs on one L4 (`serving.model_server.gpu: 1`) and
generates 5 candidates per brief instead of 3.

- **One brief:** the API asks the model server for 3 scripts in parallel, each decoded under the
  `Script` JSON schema (2–5 scenes, minified), retries an invalid one once, scores the valid ones
  with the scorer and returns them best first. On a GPU it would generate 5 and return the best
  3. Sizes and counts are the `serving:` section of `config/pipeline.yaml`.
- **Access:** the model server is private; only the API's service account can call it, with an
  identity token from the metadata server (no keys). Each service has its own service account with
  only the roles it needs. `/v1/generate` is limited to 10 calls per client IP per minute.
- **Endpoints:** `GET /health`, `GET /v1/models`, `POST /v1/generate`, `POST /v1/score`
  ([src/api_service/README.md](src/api_service/README.md)).
- **Speed (measured, [docs/experiments.md](docs/experiments.md) §5):** the model server runs on
  Cloud Run CPU, 8 vCPU: a brief takes 60–100 s (3 candidates at 5–14 tokens/s each). The Cloud
  Run L4 quota was denied on 2026-11-10; the same image and `make deploy-model` run on one L4 with
  `serving.model_server.gpu: 1` once quota exists.
  A first request after idle also waits for cold starts: the API loads the scorer at startup
  (~25 s) and the model server loads the model (~10 s).
- **Checked by** `make test-deployed` (9 smoke tests against the live URLs, all passing on
  2026-11-10), a generate from the page:
  [docs/ms3/screenshots/web_generated_script.jpg](docs/ms3/screenshots/web_generated_script.jpg),
  and `curl` against the live API (`/health` ready, then one `/v1/generate`):
  [docs/ms3/screenshots/api_curl.jpg](docs/ms3/screenshots/api_curl.jpg).
- **Deploy, roll back, costs:** [docs/deploy.md](docs/deploy.md). **Monitoring:**
  [docs/monitoring.md](docs/monitoring.md).

**Example calls** (public, no key; `/v1/generate` takes 1–1.5 min on CPU):

```bash
API=https://scriptcue-api-389187412016.us-central1.run.app
curl $API/health
curl $API/v1/models
curl -X POST $API/v1/generate -H "Content-Type: application/json" \
  -d '{"product": "Cold brew coffee", "target_audience": "college students", "length_s": 30}'
```

The response has `variants` (best first: each a `Script` with hook, scenes, CTA and hashtags,
plus its `score`), `model`, `scorer`, `candidates` and `latency_ms`. All fields: `/docs` or
[src/api_service/README.md](src/api_service/README.md).

**Deploy or redeploy** (first-time setup, rollback and costs: [docs/deploy.md](docs/deploy.md)):

```bash
make push-model push-api GIT_COMMIT=<sha>   # on the dev VM (amd64), images tagged with the commit
make push-web                               # on a laptop
make deploy-model deploy-api deploy-web     # first time: make deploy-setup after deploy-model
make test-deployed                          # 9 smoke tests against the live URLs
```

### Kubernetes (M5.2, M5.3)

The web app and the API also run on a GKE Autopilot cluster, behind one public address (an
Ingress on a reserved static IP): `/v1`, `/health`, `/docs` go to the API pods, everything else
to the web pods, so the page calls the API on its own origin. The model server stays the private
Cloud Run service, called with the `scriptcue-api` service account's ID token through Workload
Identity. An autoscaler keeps the API between 1 and 5 pods by CPU. The same manifests run on a
local kind cluster. Address: **https://scriptcue.duckdns.org** (a free DuckDNS name with a
Google-managed certificate; http on the static IP works too). Details, costs and
troubleshooting: [docs/deploy.md](docs/deploy.md) "Kubernetes on GKE"; the scaling demo with its measurements: [docs/ms5/scaling/](docs/ms5/scaling/).

```bash
make k8s-cluster                         # first time: cluster, static IP, kubectl context (~10 min)
make k8s-iam                             # first time, project owner only: image pulls + Workload Identity
make push-api k8s-push-web k8s-deploy    # images for this commit, then kubectl apply -k
make k8s-status                          # pods, services, ingress, autoscaler
make k8s-scale N=5                       # scaling demo (M5.3); N=1 to scale back
make k8s-load C=16 T=120                 # load /v1/score through the Ingress (ab) and see it scale
make kind-up kind-deploy                 # the same manifests locally: http://localhost:3000
```

Manifests: [k8s/](k8s/) (`base/` + `overlays/kind`, `overlays/gke`); checked in CI by
`.github/workflows/k8s.yml` (`tests/unit/test_k8s.py` renders every overlay).

## Milestone history

What each earlier milestone delivered and where it lives. Paths are current.

### Milestone 4 deliverables

| MS4 requirement | Where |
|---|---|
| Application design document: UI mockups and user flow, solution and technical architecture, data flow, sequence diagram, API contract, code organization | [docs/design/design_doc.md](docs/design/design_doc.md) |
| Frontend and API, containerized, one command | `make app` → frontend http://localhost:3000, API http://localhost:9000 (OpenAPI at `/docs`); [App](#app-m213), [src/frontend/README.md](src/frontend/README.md), [src/api_service/README.md](src/api_service/README.md); screenshots [docs/ms4/screenshots/](docs/ms4/screenshots/) |
| CI (GitHub Actions): build, lint and tests on every push and pull request, each component on its own | [.github/workflows/](.github/workflows/) (`api`, `pipeline`, `model_server`, `frontend`, `system`); what runs when: [docs/testing.md §5](docs/testing.md#5-continuous-integration) |
| Unit, integration and system tests; coverage ≥ 50% on the API and backend, reported in CI | [tests/unit/](tests/unit/), [tests/integration/](tests/integration/), [tests/system/](tests/system/), [src/frontend/tests/](src/frontend/tests/); coverage in each CI run's job summary ([docs/testing.md §3](docs/testing.md#3-coverage)) |
| Test documentation: strategy, tools, running the tests by hand | [docs/testing.md](docs/testing.md) |

### Milestone 3 deliverables

Changes since Milestone 2, by MS3 requirement.

| MS3 requirement | What changed since MS2 | Where |
|---|---|---|
| 1. Experiment tracking (W&B) and serverless training on Vertex AI | Final scorer (TF-IDF + frozen MiniLM ridge) trained as a Vertex AI custom job; config, metrics, the 14-config comparison table and the model are logged to W&B | [Cloud training](#cloud-training-m33), [config/vertex_scorer.yaml](config/vertex_scorer.yaml), [src/scorer/tracking.py](src/scorer/tracking.py); screenshots [docs/ms3/screenshots/](docs/ms3/screenshots/); W&B project [scriptcue-scorer](https://forge.coreweave.com/wandb/krystalqjx-harvard-university/scriptcue-scorer) (team-only) |
| 2. Serverless deployment (Cloud Run) | Three Cloud Run services: the public app and API, and a private model server (Ollama, zero-shot Qwen3.5-2B 4-bit) called with the API's own identity token. Each brief: 3 candidates generated on CPU (8 vCPU), scored and returned best first (5 → best 3 once a GPU is available). Least-privilege service accounts, a per-IP rate limit, smoke tests against the live URLs (9/9) | [Serving on Cloud Run](#serving-on-cloud-run-m37m39), [docs/deploy.md](docs/deploy.md), [src/model_server/](src/model_server/), [Makefile](Makefile); app https://scriptcue-web-389187412016.us-central1.run.app; screenshot [docs/ms3/screenshots/cloud_run_services.jpg](docs/ms3/screenshots/cloud_run_services.jpg) |
| 3. ML workflow on Vertex AI Pipelines | New pipeline: preprocess → train scorer → evaluate gate, from the raw data in GCS | [Vertex AI pipeline](#vertex-ai-pipeline-m36), [src/workflow/](src/workflow/) |
| 4. Production monitoring | One structured log line per API request (valid candidates, JSON failures, decode speed, model and scoring time, best score, rate limiting), 8 log-based metrics and a 12-tile Cloud Monitoring dashboard next to Cloud Run's own metrics (instances, billable time, GPU, cold starts), all kept as files | [docs/monitoring.md](docs/monitoring.md), [config/monitoring/](config/monitoring/), [src/api_service/request_log.py](src/api_service/request_log.py); screenshots [dashboard](docs/ms3/screenshots/monitoring_dashboard.jpg), [logs](docs/ms3/screenshots/monitoring_logs.jpg) |
| 5. Working API: documentation and tests | Tests: integration test of preprocess → train → score, unit tests for scorer inputs and W&B tracking; coverage of preprocess 99%, scorer training 95%, scoring 94% (`make coverage`). API: OpenAPI docs served at `/docs`, endpoint reference, unit tests of the new endpoints, the remote model client, the rate limit and the request log, and smoke tests of the deployment | [tests/integration/test_pipeline_stages.py](tests/integration/test_pipeline_stages.py), [tests/unit/test_scorer_helpers.py](tests/unit/test_scorer_helpers.py), [Makefile](Makefile); API: [src/api_service/README.md](src/api_service/README.md), https://scriptcue-api-389187412016.us-central1.run.app/docs (screenshot [docs/ms3/screenshots/api_docs.jpg](docs/ms3/screenshots/api_docs.jpg)), [tests/unit/](tests/unit/), [tests/deployed/](tests/deployed/) |

Other MS3 changes: the final scorer model and its composite metric ([src/scorer/README.md](src/scorer/README.md);
why this model was chosen: [docs/ms3/scorer_selection.md](docs/ms3/scorer_selection.md);
the research runs are in W&B project `scriptcue-scorer`, screenshots
[runs](docs/ms3/screenshots/wandb_research_runs.png),
[trade-off plot](docs/ms3/screenshots/wandb_research_tradeoff.png),
[comparison table](docs/ms3/screenshots/wandb_research_summary_table.png)), the brief generator (below), and the
decisions behind the re-scoped plan ([docs/decisions.md](docs/decisions.md)).

#### Brief generator: Harvard HPC and a content filter

brief_builder turns real videos into the `(Brief, Script)` pairs the generator will be
fine-tuned on (SFT). Two changes since MS2:

- **Generated on Harvard HPC, not only Gemini.** Vertex AI Gemini access for the project was
  restricted twice (2026-10-23 and 2026-11-03), most likely because of caption content. The
  stage gained a `local` backend (same prompt and response schema, any OpenAI-compatible
  server), and 5,665 of the 5,890 briefs in `briefs/v1` were written by `Qwen/Qwen3-14B` on
  vLLM, one A100 80 GB on the **Harvard FASRC Cannon cluster** (Slurm job
  `src/brief_builder/cluster/run_briefs.sbatch`, ~80 min, no GCP cost). The other 225 are the
  Gemini rows written before the restriction; every row records which model wrote it.
  Setup, the exact job, what went wrong and how the data moves to and from the cluster:
  [src/brief_builder/cluster/README.md](src/brief_builder/cluster/README.md).
- **A content filter before any text is sent to a model.** `shared/content_filter.py`
  screens each video's caption, hashtags and transcript before sampling: a video that hits a
  blocking category (sexual, hate, extremism, self-harm, hard drugs) is skipped and never
  sent to Gemini or any other generator, and emails, phone numbers, URLs and @handles are
  masked in what is sent. Skipped videos are listed in `briefs/<version>/filtered.jsonl`
  (category only, never the words). `POST /v1/generate` uses a stricter scope of the same
  filter (config `content_filter.api`): it also refuses swearing and suggestive words ("sex",
  "nsfw", ...), and it screens every script the model writes, dropping those that hit (422 if
  all do). All of this is live since API revision `scriptcue-api-00008` (`4f7dade`,
  2026-11-28). On v1 it would skip 193 of 8,919 modeling rows, so
  the next brief run writes `briefs/v2`. Details: [src/brief_builder/README.md](src/brief_builder/README.md#content-filter-what-is-screened-before-anything-is-sent-to-the-llm),
  [docs/decisions.md](docs/decisions.md) (2026-11-11); tests:
  [tests/unit/test_content_filter.py](tests/unit/test_content_filter.py).

### Milestone 2 deliverables

| Deliverable | Where |
|---|---|
| Slides | [docs/ms2/slides/ScriptCue_MS2.pdf](docs/ms2/slides/ScriptCue_MS2.pdf) |
| Virtual environment: setup docs and screenshots of the running VM | [docs/setup.md](docs/setup.md), [docs/ms2/screenshots/Running-vm.png](docs/ms2/screenshots/Running-vm.png), [docs/ms2/screenshots/vm_docker_ps.png](docs/ms2/screenshots/vm_docker_ps.png) |
| One container per component: `Dockerfile` + `pyproject.toml` / `uv.lock` (frontend: `package.json`) | [src/data_ingestion/](src/data_ingestion/), [src/preprocess/](src/preprocess/), [src/scorer/](src/scorer/), [src/api_service/](src/api_service/), [src/frontend/](src/frontend/) |
| One-command pipeline | [Makefile](Makefile) (`make pipeline`, `make run`), [docker-compose.yml](docker-compose.yml); run instructions in [Data pipeline](#data-pipeline-m25m26-m29) below |
| Data versioning (which data version each container uses) | [Data versioning](#data-versioning) below, `data/*.dvc` |
| Logs from end-to-end runs | [docs/ms2/logs/](docs/ms2/logs/) (clean-VM run: `pipeline_run_2026-10-20.log`, `make_run_2026-10-20.log`; full v1 data: `data_ingestion_v1.log`, `preprocess_v1.log`), [docs/ms2/scorer/train_run.log](docs/ms2/scorer/train_run.log) |
| Sample input → output | [docs/ms2/sample_io/api_generate.json](docs/ms2/sample_io/api_generate.json) (brief → three scored scripts) |
| Ingestion and preprocessing | [src/data_ingestion/README.md](src/data_ingestion/README.md), [src/preprocess/README.md](src/preprocess/README.md) |
| EDA (rate distributions, creator effect) | [notebooks/01_eda.ipynb](notebooks/01_eda.ipynb), figures in [docs/ms2/eda/](docs/ms2/eda/) |
| Baseline reward model: datasets, hyperparameters, model versions | [src/scorer/README.md](src/scorer/README.md), results in [docs/ms2/scorer/](docs/ms2/scorer/) |
| Experiment log and next iteration | [docs/experiments.md](docs/experiments.md) |
| App: wireframe and working skeleton | [docs/design/wireframe/](docs/design/wireframe/), [docs/ms2/app_design.md](docs/ms2/app_design.md), screenshots `docs/ms2/screenshots/app_*.png`; run with `make app` |
| Design decisions | [docs/decisions.md](docs/decisions.md) |

## References

**Data**
- Shofo. *shofo-tiktok-general-small* [Dataset]. Hugging Face, revision `93625fe8042be012276b2d88fd27860c4ee68200`. https://huggingface.co/datasets/Shofo/shofo-tiktok-general-small

**Methods**
- Rafailov, R., Sharma, A., Mitchell, E., Ermon, S., Manning, C. D., & Finn, C. (2023). Direct Preference Optimization: Your Language Model is Secretly a Reward Model. *NeurIPS 2023*. arXiv:2305.18290
- Ouyang, L., et al. (2022). Training language models to follow instructions with human feedback. *NeurIPS 2022*. arXiv:2203.02155
- Shao, Z., et al. (2024). DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models (introduces GRPO). arXiv:2402.03300
- Hu, E. J., et al. (2021). LoRA: Low-Rank Adaptation of Large Language Models. *ICLR 2022*. arXiv:2106.09685
- Qwen Team (2024). Qwen2.5 Technical Report. arXiv:2412.15115
- Sanh, V., Debut, L., Chaumond, J., & Wolf, T. (2019). DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter. arXiv:1910.01108
- Reimers, N., & Gurevych, I. (2019). Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks. *EMNLP 2019*. arXiv:1908.10084
- Efron, B., & Tibshirani, R. J. (1993). *An Introduction to the Bootstrap*. Chapman & Hall.

**Software**
- Pedregosa, F., et al. (2011). Scikit-learn: Machine Learning in Python. *JMLR* 12, 2825–2830.
- von Werra, L., et al. TRL: Transformer Reinforcement Learning. https://github.com/huggingface/trl
- Wolf, T., et al. (2020). Transformers: State-of-the-Art Natural Language Processing. *EMNLP 2020 (System Demonstrations)*.
- DVC (Data Version Control), Iterative. https://dvc.org
- uv, Astral. https://docs.astral.sh/uv
- FastAPI. https://fastapi.tiangolo.com · React. https://react.dev · Docker. https://www.docker.com
