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
| System | The running app end to end in a browser: fill in a brief, generate, switch variants, see an error state | `tests/system/` | *to be added (M4)* |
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

So the whole Python suite runs in under a minute with no credentials and no cost, which is
what lets it run in CI on every push.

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
| Playwright | System tests *(planned, `tests/system/README.md`)* |
| GitHub Actions | CI *(to be added, M4.5)* |

## 3. Coverage

The requirement is at least 50% on the API and backend.

| Scope | Coverage |
|---|---|
| `api_service` | 99% |
| `preprocess`, `scorer`, `api_service`, `shared` | 87% |
| All backend packages (adds `workflow`, `brief_builder`, `preference_builder`, `trainer`, `data_ingestion`) | 74% |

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

System tests: *to be added with the Playwright tests (M4).*

Deployed smoke tests (need `gcloud` access to the project; one generate costs about 1.5 cents):

```bash
make test-deployed       # fills the service URLs from `gcloud run services describe`
```

### Expected skips

A plain `make test` reports 10 skipped tests. This is expected:

- 8 in `tests/deployed/`: no service URLs are set.
- 2 in `tests/unit/test_trainer_data.py`: they need `transformers`, which is a dependency of
  the trainer's own project (`src/trainer/pyproject.toml`), not of the root one.

## 5. Continuous integration

*To be added with the GitHub Actions workflow (M4.5): which jobs run on each push and pull
request, how each component is built and tested on its own, and where the coverage report
appears.*
