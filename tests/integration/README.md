# Integration tests

Tests that run several components together, without external services.

- `test_api.py` (M2.13): FastAPI `TestClient` against `api_service` with `MODEL_MODE=stub`
  (`/health`, `/v1/generate`, invalid briefs, 501 for unbuilt model modes, score ordering).

Planned (MS3 / MS4):
- `test_api.py`: add `/v1/score` once it exists (M3.8).
- Pipeline chain on the 500-row sample: `data_ingestion -> preprocess -> scorer`
  with `STORAGE_MODE=local`, checking each stage's `manifest.json` and row counts.

Run: `uv run pytest tests/integration -q`
