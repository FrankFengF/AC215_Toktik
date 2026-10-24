# api_service (M2.13)

FastAPI service the frontend calls. Port 9000; interactive docs at `http://localhost:9000/docs`.

| Endpoint | In | Out |
|---|---|---|
| `GET /health` | — | `{"status": "ok", "model", "model_ready", "model_detail", "scorer"}` (generator name, whether it is ready and why not, scorer version or null) |
| `POST /v1/generate` | `Brief` | `GenerateResponse`: 3 variants, best score first (`shared/schemas.py`) |

- `model_client.py`: where scripts come from. `MODEL_MODE=mock` (default) returns sample output:
  templates filled from the brief (tone, length and optimize-for each change it); `local` asks an untrained LLM served by Ollama on the host, a placeholder for the zero-shot /
  fine-tuned model (`OLLAMA_URL`, `OLLAMA_MODEL`,
  default `qwen2.5:1.5b`; prompt from `shared/prompt_template.py`, the one the baseline and
  SFT / DPO use; 3 variants
  in parallel, JSON constrained to the `Script` schema, one retry per variant); `remote` returns
  501 until MS3. At startup `prepare()` checks Ollama and the model and loads it into memory;
  `/health` reports `model_ready` / `model_detail`. An unreachable Ollama or no valid output
  returns 502 with what to do. Setup: install Ollama, `make local-model`, `MODEL_MODE=local`.
- `scoring.py`: loads `scorer/<SCORER_VERSION>/model.joblib` (default `DATA_VERSION`, i.e. `v1`)
  once at startup and scores each variant with weights from `Brief.optimize_for`. If the model is
  missing or cannot be loaded, or scoring a request fails, the API still runs and returns the
  variants unscored (`score` and `scorer` null; the reason is in the API log).
- `scikit-learn` is pinned to the scorer's version: `model.joblib` is a pickle.

Env: `MODEL_MODE`, `OLLAMA_URL`, `OLLAMA_MODEL`, `SCORER_VERSION`, `CORS_ORIGINS` (default `http://localhost:3000,http://localhost:5173`),
plus `STORAGE_MODE` / `DATA_ROOT` / `CONFIG_PATH` as for every stage.

```bash
make app                                   # with the frontend, in Docker
# or from the repo root without Docker:
uv run --project src/api_service uvicorn api_service.main:app --app-dir src --port 9000
```

Tests: `uv run pytest tests/integration/test_api.py -q`
