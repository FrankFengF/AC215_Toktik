# Integration tests

Tests that run several components together, without external services.

- `test_api.py` (M2.13): FastAPI `TestClient` against `api_service` with `MODEL_MODE=mock`
  (`/health`, `/v1/generate`, invalid briefs, 501 for unbuilt model modes, score ordering).
- `test_pipeline_stages.py` (M3.10): the real `main()` of preprocess and scorer training on a small
  generated table, then scoring with the saved model. Checks the filters, the modeling subset, the
  manifests and the saved bundle. The MiniLM encoder is faked, so it needs no torch or download.

Planned (MS3 / MS4):
- `test_api.py`: add `/v1/score` once it exists (M3.8).

Run: `uv run pytest tests/integration -q`
