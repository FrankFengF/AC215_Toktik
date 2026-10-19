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
              ├─ model_client.generate(brief, n=3)    MODEL_MODE=mock: sample output from templates
              │                                       MODEL_MODE=local: untrained LLM (Ollama)
              └─ scoring.build_variants(...)          scorer/<version>/model.joblib, if present
              ▼
            {variants: [{id, script, score}], model, scorer, latency_ms}
```

- Request and response formats are `Brief` and `GenerateResponse` in `src/shared/schemas.py`;
  `src/frontend/src/types.ts` mirrors them.
- Variants are sorted by score, so **Variant A is the highest-scoring one**. Without a scorer
  model (fresh clone, no `make pipeline`), the API still answers and the UI shows "unscored".
- The UI always shows which generator wrote the script (`model: mock` or `model: qwen2.5:1.5b`
  above the script); mock output also carries a "Sample output" notice, so nobody mistakes
  templates for model output. `MODEL_MODE=remote` (the fine-tuned model on Cloud Run) arrives in MS3.

## Generators

| `MODEL_MODE` | What writes the script | Needs |
|---|---|---|
| `mock` (default) | Sample output: templates filled from the brief. Every field changes it — tone picks the hooks and opening line, length the number of scenes, optimize-for the CTA. Same brief → same output. | nothing |
| `local` | An **untrained** LLM served by Ollama on the host (`OLLAMA_MODEL`, default `qwen2.5:1.5b`): a placeholder where the zero-shot / fine-tuned model plugs in, so the app can already run with real generation. | Ollama installed, `make local-model`, `MODEL_MODE=local` in `.env` |
| `remote` | The fine-tuned model behind model_server (MS3). | — (501 until then) |

`local` is the placeholder for the zero-shot generator, not the M2.10 zero-shot baseline itself
(that evaluation is on `feat/M2.10-zero-shot-baseline`, planned for MS3). At startup the API checks that Ollama runs and
the model is pulled, and loads it into memory; `/health` reports `model_ready` and, if not ready,
what to do. Each request generates the 3 variants in parallel with random seeds (so Regenerate
gives new scripts), with decoding constrained to the `Script` JSON schema and one retry per
invalid variant. Ollama runs on the host because containers on a Mac cannot use the GPU; the
container reaches it at `host.docker.internal:11434`. The prompt is in `api_service/prompt.py`
until the shared template (`shared/prompt_template.py`) lands in MS3 -- then the API switches to it,
so the served model always sees the prompt it was trained on.

![local generator](screenshots/app_script_local.png)

## History

A **History** tab lists past generations (newest first, at most 20). Each entry stores the brief and
the full API response in the browser's `localStorage` (`src/frontend/src/history.ts`); clicking one
reopens its result. No backend, database or account: history is per browser and is lost if site
data is cleared. The first visit seeds 5 sample entries (`sampleHistory.ts`, generated once from the
mock generator and the v1 scorer, marked "sample"); "Clear history" removes them for good. Unreadable
or unavailable storage just means an empty history.

![history](screenshots/app_history.png)

## Changes from the MS1 mock (`docs/design/wireframe/`)

| Change | Why |
|---|---|
| "Optimize for: Saves" → **Likes** | The scorer predicts likes / comments / shares (TF guidance, decisions 2026-10-12). A Saves option could never be scored. `schemas.Metric` changed with it. |
| Removed Shorten / Stronger hook / Change tone / Export buttons | No backend for them in MS2. Kept **Regenerate** (calls the API again) and **Copy script** (plain text to the clipboard). |
| Removed Templates / account from the header; **History** kept, but browser-only | Accounts would need auth and a database the project does not otherwise need. History lives in the browser's localStorage instead (plan M4.2) -- see "History" below. |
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
