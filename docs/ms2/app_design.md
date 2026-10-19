# App skeleton (M2.13): design and changes from the MS1 mock

The MS2 app is the two MS1 screens (campaign brief → generated script) running end to end:
a React frontend calls `api_service`, which generates three variants and scores them with the
M2.9 engagement scorer.

| Brief | Generated script |
|---|---|
| ![brief](screenshots/app_brief.png) | ![script](screenshots/app_script.png) |

Sample request and response: [sample_io/api_generate.json](sample_io/api_generate.json).

## How it fits together

```
browser ──> frontend (React + Vite, nginx, :3000)
              │  POST /v1/generate  {Brief}
              ▼
            api_service (FastAPI, :9000)
              ├─ model_client.generate(brief, n=3)    MODEL_MODE=stub: templates filled from the brief
              └─ scoring.build_variants(...)          scorer/<version>/model.joblib, if present
              ▼
            {variants: [{id, script, score}], model, scorer, latency_ms}
```

- Request and response formats are `Brief` and `GenerateResponse` in `src/shared/schemas.py`;
  `src/frontend/src/types.ts` mirrors them.
- Variants are sorted by score, so **Variant A is the highest-scoring one**. Without a scorer
  model (fresh clone, no `make pipeline`), the API still answers and the UI shows "unscored".
- `MODEL_MODE=local|remote` (the real LLM) arrives in MS3; until then the generator is a stub,
  and the UI says so (`model: stub` above the script).

## Changes from the MS1 mock (`docs/design/wireframe/`)

| Change | Why |
|---|---|
| "Optimize for: Saves" → **Likes** | The scorer predicts likes / comments / shares (TF guidance, decisions 2026-10-12). A Saves option could never be scored. `schemas.Metric` changed with it. |
| Removed Shorten / Stronger hook / Change tone / Export buttons | No backend for them in MS2. Kept **Regenerate** (calls the API again) and **Copy script** (plain text to the clipboard). |
| Removed History / Templates / account from the header | Accounts would need auth and a database the project does not otherwise need. Recent generations can live in browser storage (plan M4.2). |
| Added a text input when **+ Custom** tone is chosen | `Brief` requires `tone_custom` for a custom tone. |
| Timeline built from hook + scenes + CTA | `Scene` has no label field; hook and CTA already carry their own time spans. |
| Score card: removed the "base" marker, added per-metric bars | There is no baseline-model score in MS2. The scorer returns a percentile per metric, and the overall score is their weighted mean (80% on the chosen metric). |
| Added loading and error states | Plan M2.13 / M4.2. The error state names the API URL and suggests `make app`. |

## Reading the score

The score is a **percentile against the scorer's training videos**, not a predicted engagement
rate. Within one creator the deployed scorer orders two videos correctly 54–60% of the time on
test (likes is not distinguishable from chance; see `docs/experiments.md` §1), so a gap of a few
hundredths between variants is noise; only large gaps mean much.

## Run it

```bash
make pipeline   # once, builds data/scorer/v1/model.joblib (optional: without it variants are unscored)
make app        # http://localhost:3000 (API on :9000, docs at :9000/docs)
make down
```
