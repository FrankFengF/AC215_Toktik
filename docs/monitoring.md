# Monitoring (M3.9)

How the deployed services (`scriptcue-api`, public, and `scriptcue-model`, private, on CPU)
are watched: what is measured, where it shows, and what to check when something looks wrong.
Everything is Google Cloud's own tooling (Cloud Logging + Cloud Monitoring); nothing extra runs.

## Three layers

| Layer | What it covers | Where it comes from |
|---|---|---|
| Cloud Run built-in metrics | requests, response codes, latency, instances, CPU / memory / GPU, cold starts, billable time | automatic for every Cloud Run service |
| Request log (ours) | one JSON line per `/v1/*` request: what happened **inside** it | [`src/api_service/request_log.py`](../src/api_service/request_log.py), written by the middleware in `main.py` |
| Log-based metrics + dashboard | time series over the request log, next to the built-in ones | [`config/monitoring/`](../config/monitoring/), created by `make monitoring-setup` |

Cloud Run only sees "POST /v1/generate, 200, 9 s". Whether the model wrote valid JSON, how fast it
decoded, and whether the scorer worked are only known inside the API, so the API writes them out.
A line printed as a JSON object becomes a structured entry in Cloud Logging: `severity` is its
level and every other key is a `jsonPayload` field that can be filtered and counted.

## The request log line

```json
{"severity": "INFO", "message": "generate 200", "event": "generate", "request_id": "2f1b4e686f54",
 "method": "POST", "path": "/v1/generate", "status": 200, "latency_ms": 100052,
 "model": "qwen3.5:2b-q4_K_M", "tone": "emotional", "length_s": 30, "optimize_for": "likes",
 "candidates_requested": 3, "candidates_valid": 3, "json_failures": 0, "output_tokens": 1238,
 "tok_per_s": 5.1, "model_ms": 98845, "score_ms": 1152, "variants": 3, "scored": true,
 "scorer": "v1-vertex", "scorer_failed": false, "top_score": 0.4048,
 "logging.googleapis.com/trace": "projects/scriptcue-ac215/traces/..."}
```

- **Severity** follows the status: 5xx `ERROR` (our failure), 4xx `WARNING` (bad input, rate
  limit), else `INFO`. An unhandled exception is logged with its traceback, which Error Reporting
  picks up, and still answers 500.
- **`request_id`** is also returned as the `X-Request-ID` response header, so a failed request
  seen in the browser can be found in the log. The trace field links the line to Cloud Run's own
  request log entry.
- **Not logged, by design:** the client's IP and the brief's free text (product, details,
  audience). Only the brief's options are kept.
- `/health` and `/docs` are not logged; Cloud Run's request log covers them.

## Log-based metrics

All filter `scriptcue-api` lines with `jsonPayload.event="generate"`.

| Metric (`logging.googleapis.com/user/...`) | Type | Value | Why |
|---|---|---|---|
| `scriptcue_generate_latency` | distribution, ms | `latency_ms` of a 200 | what a user waits |
| `scriptcue_model_latency` | distribution, ms | `model_ms` | the model server's share of it |
| `scriptcue_decode_speed` | distribution, tok/s | `tok_per_s` | GPU vs CPU health: ~10 on CPU (experiments.md §5) |
| `scriptcue_json_failures` | distribution | `json_failures` | generator quality: outputs that were not a valid `Script` |
| `scriptcue_top_score` | distribution, 0–1 | `top_score` | drift: a jump means the generator or the scorer changed |
| `scriptcue_generate_errors` | counter, by `status` | severity ≥ ERROR | 5xx: model unreachable, no valid output, bugs |
| `scriptcue_rate_limited` | counter | `rate_limited=true` | the cost guard at work (or a client hammering) |
| `scriptcue_scorer_failures` | counter | `scorer_failed=true` | the scorer loaded but failed; variants went out unscored |

A log-based metric only counts lines written after it was created; it does not backfill.

## Dashboard "ScriptCue serving"

Cloud Monitoring → Dashboards → **ScriptCue serving** (defined in
[`config/monitoring/dashboard.json`](../config/monitoring/dashboard.json)). Twelve tiles:

- **Built in:** requests per second by service and response class; latency p95 by service; active
  instances by service; billable instance time (the cost proxy); GPU utilization and GPU memory
  of `scriptcue-model`; container startup latency (cold starts).
- **Ours:** `/v1/generate` latency p50 / p95 with the model server's p95; decode speed; invalid
  outputs per brief; score of the best variant; 5xx / rate-limited / scorer failures; a log panel
  of the API's warnings and errors.

![Dashboard "ScriptCue serving", last day on 2026-11-11: the first four built-in tiles, with the
`make test-deployed` run on 11-10 evening and the generates on 11-11](ms3/screenshots/monitoring_dashboard.jpg)

## When something looks wrong

| Question | Look at |
|---|---|
| Is the model server running, i.e. costing money? | *Billable instance time* of `scriptcue-model`. On CPU it is billed only while a request runs; on a GPU, from start until it scales to zero, up to ~15 min after the last request |
| Why is generating slow? | *Latency p95* vs *model server p95*: if the model's share is all of it, check *decode speed* (7–14 tok/s per stream is normal on CPU; a GPU would be ≥ 50) and *startup latency* (a cold start) |
| Did the model get worse? | *Invalid outputs per brief* rising; *score of the best variant* shifting |
| Errors in the app | *Failures and refusals*, then the log panel; tracebacks in Error Reporting |

Logs Explorer queries (paste into the query box):

```
resource.type="cloud_run_revision" resource.labels.service_name="scriptcue-api" jsonPayload.event="generate"
resource.type="cloud_run_revision" resource.labels.service_name="scriptcue-api" severity>=ERROR
resource.type="cloud_run_revision" resource.labels.service_name="scriptcue-api" jsonPayload.request_id="<id from X-Request-ID>"
```

![Logs Explorer, first query, last day on 2026-11-11: 7 generate lines, one 422 (the invalid
brief sent by `make test-deployed`)](ms3/screenshots/monitoring_logs.jpg)

## Setup

```bash
make monitoring-setup   # creates or updates the 8 metrics and the dashboard; free, re-runnable
```

Needs your own `gcloud` login with `roles/editor`.

## What this does not cover

- **No alerting yet.** The likely first alert: `scriptcue-model` active for more than 2 hours
  (on CPU only requests are billed; a stuck GPU instance would cost ~$1/h). Not set up because
  it needs a notification channel.
- **The score is the scorer's prediction**, not real engagement: the dashboard can show that it
  moved, not whether the scripts got better (experiments.md §4).
- **No input drift on the brief text**, because the text is not logged; only the options are.
- Counts are per request, not per user: there are no user accounts.
