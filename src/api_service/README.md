# api_service (M2.13, M3.8)

FastAPI service the frontend calls. Port 9000; interactive docs at `http://localhost:9000/docs`.

| Endpoint | In | Out |
|---|---|---|
| `GET /health` | — | `{"status": "ok", "model", "model_ready", "model_detail", "scorer"}` (generator name, whether it is ready and why not, scorer version or null) |
| `GET /v1/models` | — | `ModelsResponse`: `model_mode`, `model` (e.g. `qwen3.5:2b-q4_K_M`), `model_ready`, `n_candidates`, `n_variants`, `scorer`, `scorer_metrics`, `git_commit` of the image |
| `POST /v1/generate` | `Brief` | `GenerateResponse`: `serving.n_candidates` scripts generated and scored (3 on CPU, 5 on a GPU), the best `serving.n_variants` (3) returned, best first (`candidates` = how many were valid). 501 unknown `MODEL_MODE`, 502 model unreachable / no valid script, 429 past `serving.generate_per_ip_per_min` (10) calls per client IP per minute, with `Retry-After` |
| `POST /v1/score` | `ScoreRequest`: `script` (a `Script`) + `optimize_for` (default `shares`) | `ScoreResponse`: the same `VariantScore` `/v1/generate` attaches to that script, plus `scorer` and `latency_ms`. 503 without a usable scorer |

All request and response models are in `shared/schemas.py`; invalid bodies get a 422 that names
the field. The API checks text with the content filter's stricter `api` scope
(`shared/content_filter.py`, config `content_filter.api`): on top of the data pipeline's blocking
categories it blocks swearing and suggestive words, which brief_builder only counts or ignores.

- **The brief.** A free-text field (`product`, `product_details`, `target_audience`,
  `tone_custom`) that hits it gets a 422, before the rate limit and any model work.
- **What the model writes.** Every candidate script is checked (hook, each scene's shot,
  voiceover and on-screen text, CTA, hashtags). Scripts that hit are dropped before ranking, so a
  response can have fewer than 3 versions; if all are dropped, the answer is a 422 that names the
  categories and asks to try again or rephrase. The system prompt also asks for brand-safe
  language, so fewer get dropped.

The request log records categories only, never the text: `content_blocked` for a brief,
`candidates_blocked` and `blocked_categories` for scripts. All of this is live since revision
`scriptcue-api-00008` (`4f7dade`, 2026-11-28).

- `model_client.py`: where scripts come from. `MODEL_MODE=mock` (default) returns sample output:
  templates filled from the brief (tone, length and optimize-for each change it); `local` asks
  Ollama on the host (`OLLAMA_URL`, `OLLAMA_MODEL`, default `serving.model`: the zero-shot
  `qwen3.5:2b-q4_K_M` that is served, which `make local-model` pulls; with `serving.model_gguf` set
  it creates the SFT model from its GGUF instead); `remote` asks the model_server on Cloud Run
  (`src/model_server/`, model `serving.model`), sending a Google ID token for `MODEL_SERVER_URL`
  and retrying Cloud Run's 429 / 500 / 503 twice. local and remote share everything else: the
  prompt of `serving.prompt_version` (v2 = `shared/prompt_template.py`, the SFT model's training
  prompt; v1 = `prompt.py`, zero-shot); variants in parallel; one-line JSON constrained to the `Script` schema
  with 2–5 scenes; one retry per variant. At startup `prepare()` checks the backend and the model
  and loads it into memory (in the background for remote, so a sleeping model server does not
  delay startup); `/health` reports `model_ready` / `model_detail`. An unreachable backend or no
  valid output returns 502 with what to do. Setup: install Ollama, `make local-model`,
  `MODEL_MODE=local`; or for remote from a laptop, `gcloud run services proxy scriptcue-model
  --region=us-central1 --port=8081` and `MODEL_SERVER_URL=http://localhost:8081`.
- `scoring.py`: loads `scorer/<SCORER_VERSION>/model.joblib` (default `DATA_VERSION`, i.e. `v1`)
  once at startup and scores each variant with weights from `Brief.optimize_for`. If the model is
  missing or cannot be loaded, or scoring a request fails, the API still runs and returns the
  variants unscored (`score` and `scorer` null; the reason is in the API log). `/v1/score` uses the
  same function, so a script gets the same score from both endpoints; it returns 503 instead,
  since it has nothing else to return. The score rewards share-asking CTA wording (experiments.md
  §4A), so read a jump after editing only the CTA with that in mind.
- `scikit-learn` is pinned to the scorer's version: `model.joblib` is a pickle.
- `request_log.py`: one JSON log line per `/v1/*` request (status, latency, valid candidates,
  JSON failures, decode speed, scores; never the client IP or the brief's free text). Cloud
  Logging parses it; the metrics and dashboard built on it are in `docs/monitoring.md`. The
  line's `request_id` is returned as the `X-Request-ID` header.
- `rate_limit.py`: the public API's cost guard. Each `/v1/generate` keeps the model server busy
  for about a minute, so one client IP gets `serving.generate_per_ip_per_min` per minute (0 = off).
  The IP is the last `X-Forwarded-For` entry on Cloud Run (the one it appends; earlier ones can be
  forged), and the second-to-last behind the GKE Ingress, whose load balancer appends the client
  and then itself (`PROXY_ENTRIES_AFTER_CLIENT=1`, set by `k8s/overlays/gke`). Counted in memory
  per instance (per pod on GKE), so it is approximate across instances.

Env: `MODEL_MODE`, `OLLAMA_URL`, `OLLAMA_MODEL`, `MODEL_SERVER_URL`, `SCORER_VERSION`,
`CORS_ORIGINS` (default `http://localhost:3000,http://localhost:5173`), `GIT_COMMIT` (shown by
`/v1/models`), plus `STORAGE_MODE` / `DATA_ROOT` / `CONFIG_PATH` as for every stage. Config:
`serving.n_candidates` / `n_variants`, and for remote `serving.model` / `num_thread` / `request_timeout_s`.

```bash
make app                                   # with the frontend, in Docker
# or from the repo root without Docker:
uv run --project src/api_service uvicorn api_service.main:app --app-dir src --port 9000
```

Tests: `uv run pytest -q tests/integration/test_api.py tests/unit/test_api_models_score.py tests/unit/test_model_client_remote.py`
