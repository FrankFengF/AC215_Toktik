# System tests

End-to-end tests of the running app (M4.6): the containers `docker compose --profile app up`
starts, used the way the browser and a user use them. Nothing inside the app is mocked except
the generator (`MODEL_MODE=mock`, the default), so no model or credentials are needed.

How the app is set up for them (`make system-up`):

1. `make_raw.py` writes a 200-row synthetic raw table to `data/raw/ci/` (same columns as
   data_ingestion's output; no dataset download).
2. The real **preprocess** and **scorer** containers turn it into `data/processed/ci/` and
   `data/scorer/ci/model.joblib`.
3. `api_service` (:9000) and `frontend` (:3000) start with `SCORER_VERSION=ci`; the target
   waits until `/health` reports that scorer.

What `test_system.py` checks:

| Part | Test |
|---|---|
| API over HTTP | `/health`; `/v1/generate` returns 3 scored variants, best first, weights led by the chosen metric; `/v1/score` agrees with generate; invalid briefs and content-filter hits are 422; CORS allows the web origin; the rate limit answers 429 with `Retry-After` |
| Web app in Chromium (Playwright) | fill in a brief → Generate → 3 versions with scores and the percentile footer → switch version → Copy script (clipboard) → the result is in History; a 502 from the API shows the error state |

Run (needs Docker and uv; about 5 minutes the first time, mostly image builds):

```bash
uv run --with "playwright>=1.48" playwright install chromium   # once
make system-test     # system-up, run the tests, then docker compose down
```

Or against an app you already started (`make system-up`, or your own `make app`):

```bash
SCRIPTCUE_SYSTEM_API_URL=http://localhost:9000 SCRIPTCUE_SYSTEM_WEB_URL=http://localhost:3000 \
  SCRIPTCUE_SYSTEM_SCORER=ci uv run --with "playwright>=1.48" pytest -q -rs tests/system
```

Without `SCRIPTCUE_SYSTEM_API_URL` every test here is skipped, so `make test` stays offline.
Leave `SCRIPTCUE_SYSTEM_SCORER` empty to run against an app without a scorer (the score checks
are then skipped). The rate-limit test runs last because it uses up this client's quota for a
minute. CI (`.github/workflows/system.yml`) builds the four images first with its Docker layer
cache, then runs `make system-test SYSTEM_BUILD=0`, which uses those images and builds nothing
(`docs/testing.md` section 5).
