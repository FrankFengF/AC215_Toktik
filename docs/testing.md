# Testing

How ScriptCue is tested, which tools it uses, and how to run the tests on your own machine.
Numbers are from `main` at `621436f` (2026-11-28).

## 1. Strategy

Tests run in layers. Each layer checks something the layer below cannot.

| Layer | What it checks | Where | Count |
|---|---|---|---|
| Unit | One function or module on small hand-made inputs: preprocess filters, scorer helpers, schemas, the content filter, the rate limit, prompts, the pipeline definition, the trainer's data code | `tests/unit/` | 380 |
| Integration | Several components together: the API through FastAPI's `TestClient`; preprocess → scorer training → scoring on a generated table | `tests/integration/` | 57 |
| Frontend | React components and the API client (Vitest + Testing Library, jsdom) | `src/frontend/tests/` | ~70 |
| System | The running app (`docker compose`, with a scorer the real preprocess and scorer containers trained on synthetic data) over HTTP and in a headless Chromium: generate, score, 422 / 429, CORS; fill in a brief, generate, switch versions, copy, History, the error state | `tests/system/` | 11 |
| Deployed smoke | The live Cloud Run services: health, docs, generate, score, a private model server, CORS | `tests/deployed/` | 8 |

The tests do not use the cloud, real models or real data:

- **No GCP.** `STORAGE_MODE=local` and a temporary `DATA_ROOT` replace GCS. Fakes stand in
  for GCS, Secret Manager and the Vertex metrics panel.
- **No real models.** The API runs with `MODEL_MODE=mock`, which fills templates from the
  brief. Scorer tests replace the MiniLM encoder with a small deterministic fake, so nothing
  is downloaded.
- **No W&B.** `WANDB_MODE=disabled`, or a fake `wandb` module that records every call.
- **Small generated data.** For example, 40 fake creators × 5 videos with a fixed seed, plus a
  few rows built to be caught by a filter. Results are the same on every run.

So the unit and integration suite runs in about two minutes with no credentials and no cost,
which is what lets it run in CI on every push. The system tests use the same rules: the
generator is `mock`, and the scorer is trained on a synthetic table by the real containers.

The deployed smoke tests are the one exception. They call the real services, cost about 1.5
cents per generate, and are skipped unless their URLs are set (`make test-deployed`).

What the tests do not measure is model quality. That lives in `metrics.json`, W&B, the
pipeline's evaluate gate and `docs/experiments.md`.

## 2. Tools

| Tool | Used for |
|---|---|
| pytest | All Python tests (`pyproject.toml`: `testpaths = ["tests"]`, `pythonpath = ["src"]`) |
| pytest-cov | Coverage of the backend packages |
| FastAPI `TestClient` | API tests without starting a server |
| ruff | Python lint (line length 100) |
| Vitest + Testing Library + jsdom | Frontend tests |
| ESLint, Prettier | Frontend lint and formatting |
| Playwright (Python, Chromium) | System tests in a real browser (`tests/system/`) |
| Docker Compose | Starts the app for the system tests (`make system-test`) |
| GitHub Actions | CI (`.github/workflows/`, section 5) |

## 3. Coverage

The requirement is at least 50% on the API and backend.

| Scope | Coverage | Reported by |
|---|---|---|
| `api_service` (the API) | 99% | `api.yml` |
| Pipeline packages: `data_ingestion`, `preprocess`, `scorer`, `brief_builder`, `preference_builder`, `trainer`, `workflow`, `shared` | 71% | `pipeline.yml` |
| `preprocess`, `scorer`, `api_service`, `shared` (`make coverage`, locally) | 87% | — |

The CI numbers are from the first CI runs on `feat/M4.5-ci` (`2ab02d4`); each run's job summary
has the current table per file.

The lowest-covered files are research scripts and the GPU training scripts, which run on
Colab or a cluster rather than in tests: `trainer/sft.py` and `trainer/dpo.py` (0%),
`trainer/merge.py` (21%), `scorer/reward_probe.py` (0%) and `scorer/permutation_test.py` (34%).

## 4. Running the tests manually

Requirements: [uv](https://docs.astral.sh/uv/) for Python. Node.js and npm for the frontend.
Run every command from the repository root unless it says otherwise.

```bash
uv sync                  # once: install Python dependencies

make test                # all Python tests (unit + integration; deployed tests skip)
make coverage            # the same, with a coverage report for preprocess, scorer, api_service
make lint                # ruff

# one layer or one file
uv run pytest tests/unit -q
uv run pytest tests/integration -q
uv run pytest tests/unit/test_preprocess.py -q

# coverage over all backend packages
uv run pytest -q --cov=preprocess --cov=scorer --cov=api_service --cov=shared \
  --cov=workflow --cov=brief_builder --cov=preference_builder --cov=trainer \
  --cov=data_ingestion --cov-report=term-missing
```

Frontend:

```bash
cd src/frontend
npm ci                   # once
npm test                 # Vitest
npm run lint             # ESLint
npm run format:check     # Prettier
```

System tests (need Docker; about 5 minutes the first time, mostly image builds). They train
`scorer/ci` on a synthetic table, start the app, run `tests/system/` and stop the app:

```bash
uv run --with "playwright>=1.48" playwright install chromium   # once
make system-test
```

Against an app that is already running, and other options: `tests/system/README.md`.

Deployed smoke tests (need `gcloud` access to the project; one generate costs about 1.5 cents):

```bash
make test-deployed       # fills the service URLs from `gcloud run services describe`
```

### Expected skips

A plain `make test` reports 21 skipped tests. This is expected:

- 11 in `tests/system/`: no running app (`SCRIPTCUE_SYSTEM_API_URL` is not set).
- 8 in `tests/deployed/`: no service URLs are set.
- 2 in `tests/unit/test_trainer_data.py`: they need `transformers`, which is a dependency of
  the trainer's own project (`src/trainer/pyproject.toml`), not of the root one.

## 5. Continuous integration

GitHub Actions runs one workflow per component, in `.github/workflows/`. A component's
workflow starts on a push or pull request only when one of its own files changes (`paths:`),
so changing the frontend does not rebuild the model service or rerun the pipeline tests.
`src/shared/` is used by both the API and the pipeline, so changing it starts both.

| Workflow | Starts when these change | Jobs |
|---|---|---|
| `api.yml` | `src/api_service/`, `src/shared/`, `src/scorer/` (the API image copies its scoring code), `config/`, the API tests | ruff → pytest (unit + integration), coverage of `api_service` → build the image |
| `pipeline.yml` | `src/{data_ingestion,preprocess,scorer,brief_builder,preference_builder,trainer,workflow,shared}/`, `config/`, the pipeline tests | ruff → pytest (unit + integration), coverage of those packages → build each stage image (matrix) |
| `model_server.yml` | `src/model_server/` | build the Ollama image with a ~100 MB model instead of the deployed one, start it, check `/api/tags` and one `/api/chat` |
| `frontend.yml` | `src/frontend/` | `npm ci` → ESLint → Prettier → Vitest → `tsc` + `vite build` → build the nginx image |
| `system.yml` | every pull request (one that changes only `docs/` and `*.md` files skips the test), pushes to `main` and `milestone4` | build the four app images with the layer cache → `make system-test SYSTEM_BUILD=0`: the whole app, section 1 |

Every workflow can also be started by hand (Actions → the workflow → Run workflow). Images are
built but never pushed; CI uses no secrets and no GCP. Deploying stays manual (`make deploy`)
until Milestone 5.

**How `system.yml` is kept fast.** Building its four images (preprocess, scorer, api_service,
frontend) from scratch took about 3 of its 5–6 minutes, because every run downloaded torch and
the MiniLM snapshot again. Three things avoid repeated work:

- *Docker layer cache.* `docker/bake-action` builds the images from `docker-compose.yml` (the
  same Dockerfiles, build arguments and image names as `make system-test`) and keeps every layer
  in the GitHub Actions cache (`type=gha,mode=max`, one scope per image). A layer is reused when
  its Dockerfile instruction and everything it depends on are unchanged: the files it copies,
  `uv.lock`, the layers before it, the base image. Otherwise it and every later layer are rebuilt,
  so editing `src/api_service/main.py` rebuilds only the last layers of the API image, while
  editing `src/api_service/uv.lock` downloads torch again. The scopes (`preprocess`, `scorer`,
  `api_service`, `frontend`) are the ones the image builds in `api.yml`, `pipeline.yml` and
  `frontend.yml` use for the same Dockerfiles, so these workflows reuse each other's layers.
  The build runs inside the Docker daemon (buildx's `docker` driver), so the images land where
  `docker compose` looks for them; `make system-test SYSTEM_BUILD=0` then runs the same steps as
  locally without building anything. The default `docker-container` driver would stream each
  image into the daemon as a tarball, about 80 s more for these four. The daemon can use the
  GitHub Actions cache only because the runner's Docker (29) uses the containerd image store.
  Locally, `make system-test` still builds with `docker compose`.
- *Playwright's browsers* (`~/.cache/ms-playwright`) are cached under the Playwright version,
  since each version downloads its own Chromium build. The system packages Chromium needs are
  still installed with apt on every run (`--with-deps`, about 20 s).
- *Pull requests that change only documentation* (`docs/`, `*.md`) skip the test. A first
  `changes` job looks at the changed files, and `system-test` is then skipped by its `if:`,
  which GitHub counts as passed. This is not `paths-ignore:` on the trigger: `system-test` is set
  as a required check on `main`, and a required check whose workflow never started stays
  pending. Pushes to `main` and `milestone4` always run the test.

Measured on PR #57 (2026-12-08): 194–243 s over three runs with a warm cache, against 307–364 s
before. Of that, 55–70 s is downloading and unpacking the cached layers, and the tests alone
varied from 52 to 90 s. A cold run (the "no-cache" option) took 410 s, longer than before,
because it also writes the ~1.2 GB of layers to the cache.

Limits of the layer cache:

- GitHub keeps at most 10 GB of cache per repository, shared by every workflow, and deletes the
  least recently used entries when it is over, as well as any entry unused for 7 days. The
  four images take about 1.2 GB of it (compressed); the largest layers are the `uv sync` layers
  with torch, about 410 MB (scorer) and 330 MB (api_service). `model_server.yml` alone keeps a
  ~3 GB Ollama layer. When a layer has been evicted, it is rebuilt: that run is as slow as a
  cold one, but its result is the same.
- A run can read the cache of its own branch and of `main`. A pull request starts from `main`'s
  layers; the layers it changes are saved for that pull request only, until it is merged and a
  run on `main` saves them.
- The base images (`python:3.11-slim`, `node:24-alpine`, `nginx:alpine`) are tags, not digests,
  so a new release of one rebuilds every layer above it, once.
- Not cached: the apt packages for Chromium, training `scorer/ci` (~25 s) and the tests (~50 s).
- To build without the cache (a layer you suspect, or to time a cold build): Actions → system →
  Run workflow, with "no-cache" ticked. That run saves fresh layers to the cache.

**What fails the pipeline:** a ruff, ESLint or Prettier error; any failing test; coverage
below 50% (`--cov-fail-under=50` in `api.yml` and `pipeline.yml`); a TypeScript or Vite build
error; a Docker image that does not build; the model server not serving its model; the app
not becoming healthy in `system.yml`.

**Where coverage is reported:** in each run of `api.yml` and `pipeline.yml`, the job summary
(the run's page on GitHub) shows the coverage table per file, and the HTML report is attached
to the run as the artifact `coverage-api` / `coverage-pipeline`. The full table is also in the
"Unit + integration tests" step log.
