# Integration tests

Tests that run several components together, without external services.

Planned (MS3 / MS4):
- `test_api.py`: FastAPI `TestClient` against `api_service` with `MODEL_MODE=stub`
  (`/health`, `/v1/generate`, `/v1/score`, valid and invalid requests).
- Pipeline chain on the 500-row sample: `data_ingestion -> preprocess -> scorer`
  with `STORAGE_MODE=local`, checking each stage's `manifest.json` and row counts.

Run: `uv run pytest tests/integration -q`
