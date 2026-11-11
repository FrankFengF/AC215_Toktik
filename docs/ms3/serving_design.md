# MS3 serving design: the zero-shot model behind the API, on Cloud Run

Owner: Nate. Status: draft for review (2026-11-05). Plan steps: M3.7 (model_server),
M3.8 (api_service upgrade & deploy), M3.9 (monitoring), the API part of M3.10 (tests), and the
serving evidence for M3.11.

Acceptance comes from two sources, both read for this design: plan §5.2 M3.7–M3.11
(`docs/plan/ScriptCue_AC215_Project_Plan.pdf`, git-ignored; get it from the team chat) and the
course's Milestone 3 page (objectives 2, 4 and 5 and the deliverables: Cloud Run deployment
reachable by staff with redeploy docs, Cloud Logging with docs on how to read it, a documented and
tested API, a curl screenshot). Neither asks for load tests, alerting or a UI in MS3 (the frontend
is Milestone 4), so the deployed frontend stays a stretch goal.

## 1. Intent

MS3 asks for "a running system": a model behind an API, deployed serverless, reachable by the
teaching staff, documented, tested and logged. Today the app runs only on a laptop or the dev VM,
and its generator is either templates (`MODEL_MODE=mock`) or an Ollama model on the same machine
(`MODEL_MODE=local`). `MODEL_MODE=remote` exists only as a 501 placeholder.

This work replaces that placeholder with a real deployment: the **zero-shot Qwen3.5-2B** base
model served on **Cloud Run (CPU)**, called by the existing `api_service`, which scores and ranks
the variants with the scorer and is itself deployed on Cloud Run. It is deliberately the zero-shot
model: MS3 has no fine-tuned adapter yet, and the serving path must be ready for one later
(section 10).

### What the TF sees at the MS3 presentation

1. A public URL (`https://scriptcue-api-<hash>.us-central1.run.app`). A `curl` of
   `POST /v1/generate` with a brief returns scripts written by Qwen3.5-2B, each with the scorer's
   score, sorted best first. This is the required "curl screenshot".
2. `/docs` on the same URL: FastAPI's Swagger UI, where requests can be tried in the browser.
3. Cloud Logging: one structured line per request (latency, model, status, JSON validity), plus a
   small Cloud Monitoring dashboard.
4. `docs/deploy.md`: how to deploy, redeploy and roll back, in a few commands.
5. Stretch: the React frontend on Cloud Run too, so the TF can click through the app.

## 2. Goals, non-goals, anti-goals

**Goals**
- G1. `model_server` on Cloud Run: Ollama serving `qwen3.5:2b` (quantised), CPU only, not public.
- G2. `api_service` `MODEL_MODE=remote`: calls `model_server` with a Google identity token; same
  generation behaviour as `local` (JSON-schema-constrained output, one retry per variant, clear
  502 when nothing valid comes back).
- G3. `api_service` on Cloud Run, public, loading the scorer from the bucket.
- G4. Least-privilege IAM: each service runs as its own service account with only the roles it
  needs; `model_server` accepts calls only from the API's service account.
- G5. One-command deploys (`make deploy`, or per service) with images tagged by git commit, and
  `docs/deploy.md` (deploy, redeploy, roll back, change model version).
- G6. Monitoring: structured JSON request logs from both services into Cloud Logging, log-based
  metrics, one dashboard, `docs/monitoring.md`.
- G7. Tests: unit + integration tests for the remote path with a fake model server; an opt-in test
  against the deployed URL. API documented by `/docs` plus README curl examples.
- G8. Plan M3.8 endpoints: `GET /v1/models` (what is deployed) and `POST /v1/score` (score a given
  Script; exposes the reward model on its own).

**Non-goals**
- Training, SFT / DPO, adapters: other tasks. Serving only has to make swapping the model later a
  config change plus one conversion step (section 10).
- GPU serving (vLLM, L4): no quota. Stretch only if quota appears.
- Accounts, a database, rate limiting beyond Cloud Run's own limits.
- Vertex AI Endpoints: they cannot scale to zero, so they bill around the clock.

**Anti-goals** (would make this a failure even if it "works")
- A deployment that only one person can reproduce, or that needs a laptop's state.
- Any key file or secret in git or baked into an image. (Nothing here needs one; see section 6.)
- A public `model_server`: anyone could burn CPU on our bill.
- A cold or broken demo: the first request on stage taking minutes or timing out.
- Breaking `make app` / `make run` / the existing tests: `mock` stays the default locally.

## 3. Architecture

```
 curl / browser ──HTTPS──► scriptcue-api  (Cloud Run, public)
                            │  FastAPI api_service, MODEL_MODE=remote
                            │  scorer: model.joblib read from gs://scriptcue-ac215/scorer/<ver>/
                            │  runs as SA scriptcue-api
                            │
                            └──HTTPS + ID token──► scriptcue-model  (Cloud Run, private)
                                                    Ollama + qwen3.5:2b baked into the image
                                                    runs as SA scriptcue-model (no roles)

 (stretch) browser ──► scriptcue-web (Cloud Run, public): nginx + React bundle,
                         VITE_API_URL = the scriptcue-api URL
```

Why two services, not one container: the model is the part that changes (zero-shot now, SFT/DPO
later, maybe GPU later) and the part that needs the most CPU and memory. Splitting lets each be
sized, scaled and redeployed on its own, and the API keeps working (`/health`, `/v1/score`) when
the model is down. It also matches plan M3.7 / M3.8.

Why Ollama, not transformers in the API: on CPU only a quantised model is fast enough (the M2.10
baseline measured ~186 s per script for 2B in float32 with transformers), and Ollama gives
schema-constrained JSON decoding, which removes the small model's format failures (2B schema
pass was 4/5 unconstrained). `api_service` already speaks Ollama's API in `local` mode, so `remote`
is the same client pointed at another URL with an auth header.

## 4. model_server (G1)

- New `src/model_server/` with a Dockerfile `FROM ollama/ollama:<pinned version>`. The build pulls
  the model so the weights are **in the image** (no download on cold start). No Python, so this
  container deviates from the repo's `python:3.11-slim` + `uv` convention; record that in
  `docs/decisions.md`.
- Model tag pinned in `config/pipeline.yaml` (new `serving:` block, e.g.
  `serving.model: qwen3.5:2b-q4_K_M`), passed as a build arg by the Makefile and used by the API at
  runtime. Not hard-coded in the Dockerfile or code. The exact tag (`2b` vs `2b-q4` etc.) is chosen
  from the measurement in section 9.
- Thinking mode off: Qwen3.5 is a thinking model; requests send Ollama's `think: false` (the M2.10
  baseline also ran non-thinking). Confirm in the measurement.
- Cloud Run settings (starting point, tuned by section 9): listens on Cloud Run's `$PORT` (8080) via
  `OLLAMA_HOST`; `OLLAMA_KEEP_ALIVE=-1` (keep the model loaded for the container's life);
  `OLLAMA_NUM_PARALLEL` = number of variants; 4 vCPU / 8 GiB; request timeout ≥ 300 s;
  `--no-allow-unauthenticated`; min instances 0, max instances 1–2; CPU only.
- Service account `scriptcue-model` with **no project roles**: it reads nothing from GCP.

## 5. api_service changes (G2, G3, G8)

**`MODEL_MODE=remote`** in `src/api_service/model_client.py`:
- Base URL from `MODEL_SERVER_URL` (env). Same `/api/chat` request as `local`, plus
  `Authorization: Bearer <ID token>` with audience = `MODEL_SERVER_URL`, fetched through
  `google-auth` (on Cloud Run it comes from the metadata server for `scriptcue-api`; no key file).
  Tokens are cached until shortly before expiry.
- Same behaviour as `local`: schema-constrained output, one retry with a new seed per variant,
  variants requested in parallel, 502 with a readable reason when none validate.
- The HTTP timeout becomes configurable (`local` uses 120 s; a cold 2B on CPU may need more).
- `prepare()` for `remote` does a cheap reachability check (`/api/tags` with the token, short
  timeout) and reports it in `/health`; it must not block API startup on a cold model server.
- `/health` and `GenerateResponse.model` report the model tag (e.g. `qwen3.5:2b-q4_K_M`), not just
  `"remote"`.
- Prompt: the shared template the trainer will use (`shared/prompt_template.py` from the M2.10
  branch) once that branch is merged; until then the current `api_service/prompt.py`. Serving and
  training must render the same prompt.
- Number of variants: stays configurable; default 3 (see open questions, section 12).

**New endpoints (plan M3.8)**
- `GET /v1/models`: generator mode, model tag, scorer version, git commit of the image.
- `POST /v1/score`: body = a `Script` plus `optimize_for`; returns the same `VariantScore` that
  `/v1/generate` attaches. 503 if no scorer is loaded. Schemas go in `src/shared/schemas.py`.

**Scorer on Cloud Run**: `STORAGE_MODE=gcs`, `GCS_BUCKET=scriptcue-ac215`, `SCORER_VERSION` set
explicitly (which version: section 12). The image already contains the MiniLM encoder. Config has
no compose mount on Cloud Run, so `config/pipeline.yaml` is baked into the deployed image (the
`src/with-config.Dockerfile` pattern from the M3.3 branch, or an equivalent COPY in a deploy
image). Starting size 2 vCPU / 4 GiB (torch + MiniLM), timeout ≥ model timeout × 2 + margin,
min 0 / max 2 instances, public (`--allow-unauthenticated`).

**CORS**: `CORS_ORIGINS` gets the frontend's Cloud Run URL if the stretch frontend is deployed.

## 6. Identity and IAM (G4)

By default the two services cannot talk to each other or to the bucket; every link below is an
explicit role binding:

| Identity | Role | On | Why |
|---|---|---|---|
| SA `scriptcue-api` | `roles/run.invoker` | service `scriptcue-model` | only the API may call the model |
| SA `scriptcue-api` | `roles/storage.objectViewer` | bucket `scriptcue-ac215` | read the scorer model |
| SA `scriptcue-model` | none | — | needs no GCP access |
| `allUsers` | `roles/run.invoker` | service `scriptcue-api` (and `scriptcue-web`) | public, as MS3 requires |

New service accounts rather than reusing `scriptcue-pipeline`, which holds `storage.objectAdmin`,
Vertex and Artifact Registry write: a public API should not run with those. Writing logs needs no
extra role on Cloud Run. No secrets are involved: identity tokens come from the metadata server.
The commands that create these go in `docs/deploy.md` (one-time setup).

**Who can run what.** Teammates hold `roles/editor`; only Frank holds `roles/owner`. Editor can
create service accounts, push images and create / update Cloud Run services (including acting as
a service account), but **cannot change project or Cloud Run IAM policies**
(`run.services.setIamPolicy` is not in `roles/editor`). The bucket is different: its default
policy gives `projectEditor` the role `roles/storage.legacyBucketOwner`, which includes
`storage.buckets.setIamPolicy`, so any editor can already add the `objectViewer` binding
(checked 2026-11-05 with `testIamPermissions`). So the setup splits:
- **One-time, needs IAM rights:** create the two SAs and the three bindings (`make deploy-setup`).
  The two `run.invoker` bindings need `roles/run.admin`; Frank grants it to Nate once
  (open item, section 12), then Nate runs the whole setup.
- **Every later deploy:** any editor, from a laptop signed in with `gcloud auth login` or from
  the VM signed in as themselves. Deploys never change IAM, so they need no extra role. (The VM's
  default identity `scriptcue-pipeline` has no Cloud Run role; deploys use personal credentials.)
- `allUsers` bindings can be blocked by the org's "Domain restricted sharing" policy;
  `docs/setup.md` already documents the per-project override. Check it before the first deploy.

## 7. Build and deploy (G5)

- Images: `us-central1-docker.pkg.dev/scriptcue-ac215/scriptcue/{model_server,api_service,frontend}:<git short sha>`.
  Cloud Run runs `linux/amd64`; laptops are Apple Silicon, so builds use
  `--platform linux/amd64` (or run on the `scriptcue-dev` VM, which is amd64 and much faster for
  the torch layer). Cloud Build is **not** enabled in the project; local/VM builds avoid needing it.
- Makefile: `make deploy-model`, `make deploy-api`, `make deploy` (both, model first), stretch
  `make deploy-web`; plus `make deploy-setup` (one-time: service accounts + bindings) if that keeps
  the docs shorter. Each deploy builds, pushes and runs `gcloud run deploy` with the settings above,
  and prints the URL.
- Rollback: Cloud Run keeps revisions; `docs/deploy.md` shows
  `gcloud run services update-traffic <svc> --to-revisions=<rev>=100`.
- Changing the model version = change `serving.model` in config, `make deploy-model`, then
  `make deploy-api` (so `/v1/models` reports it).
- Region `us-central1`, project `scriptcue-ac215`, values read from `.env` / config, not
  hard-coded in the Makefile.

## 8. Monitoring (G6, plan M3.9)

- `api_service` writes **one JSON line per request** to stdout: `request_id`, `endpoint`, `status`,
  `latency_ms`, `model`, `n_variants_requested`, `n_valid`, `json_failures`, `scorer_version`,
  `optimize_for`. Cloud Run turns JSON stdout into `jsonPayload` fields in Cloud Logging; plain
  `logging` output elsewhere stays as is. Exceptions are logged with stack traces so Error Reporting
  picks them up automatically.
- `model_server` (Ollama) logs as it does; Cloud Run's own request logs give its latency and status.
- Log-based metrics: request count, 5xx rate, latency distribution (for p95), JSON-failure count.
  One Cloud Monitoring dashboard with those four.
- `docs/monitoring.md`: what is logged, where to look, example Logs Explorer queries, screenshots.

## 9. Measure first

Before choosing sizes, measure on `scriptcue-dev` (e2-standard-4, 4 vCPU: closer to Cloud Run than
an M-series laptop) with Ollama and **our** prompt + schema: seconds per variant, 3 in parallel,
tokens/s, JSON validity, thinking off, for the `2b` tags (and `0.8b` as the fallback reference).
This sets the CPU/memory, `OLLAMA_NUM_PARALLEL`, timeouts and the variant count. Record the
numbers in `docs/experiments.md`. If 3 variants on 2B take far too long for a live demo (my rough
bar: over ~90 s warm), raise it with the team before falling back to 0.8B.

## 10. Later: swapping in the fine-tuned model

SFT / DPO will produce a LoRA adapter on the base model. Ollama cannot load a PEFT adapter
directly: the path is merge → convert to GGUF → quantise → `ollama create` from a Modelfile →
new `serving.model` tag → `make deploy-model`. That script is out of scope here; the design only
guarantees nothing else changes. If a GPU becomes available, vLLM (which loads LoRA directly)
replaces Ollama inside `model_server` behind the same API contract.

## 11. Tests and evidence (G7, M3.11)

- Unit: remote client (auth header present, `think: false` sent, timeout and retry behaviour,
  502 on all-invalid), the JSON request-log line, `/v1/models`, `/v1/score`.
- Integration (`tests/integration/test_api.py`): `MODEL_MODE=remote` against a fake Ollama
  (monkeypatched HTTP), no network, no GCP, so CI and every laptop can run it.
- `tests/integration/test_deployed.py`: skipped unless `DEPLOYED_API_URL` is set; hits the real
  service (`/health`, `/v1/models`, one `/v1/generate`).
- Docs: README MS3 section (how to call the API, with curl), `docs/deploy.md`,
  `docs/monitoring.md`, `src/api_service/README.md` updated, `docs/status.md` ticks,
  `docs/decisions.md` rows.
- Screenshots in `docs/ms3/screenshots/`: curl response, `/docs`, the two Cloud Run services,
  Logs Explorer with request lines, the dashboard.

## 12. Constraints and coordination

- Repo conventions (AGENTS.md): docstring headers, config/env not hard-coded, `SAMPLE_N` where it
  applies, English, `feat/<step>-<name>` branch + PR, no Claude attribution, commits only after
  Nate's OK.
- Cost: min instances 0 everywhere; for the presentation, set the model server to min 1 shortly
  before and back to 0 after (in `docs/deploy.md`). Max instances capped. Free-trial billing ends
  ~2026-12-09.
- Cold starts (builder's call, made here): staff may curl the URL at any time, not only during the
  presentation, so the cold path must work, not just be fast. The API's model timeout is longer
  than a measured model-server cold start; `/health` answers immediately and reports the model as
  "not ready" instead of blocking; the README states how long a first request after idle takes
  (measured). No always-on instance outside the presentation window.
- Shared VM: building on it is fine; never run the full pipeline there with `STORAGE_MODE=gcs`.

**Open, to settle with the team (not decided here)**
- Base model: Nate chose **2B** for serving; the M2.10 branch pinned **0.8B** (2026-10-24).
  Training and serving should share one base.
- Scorer version for the deployed API: `v1-vertex` (Krystal's PR #25) or a retrained `v1`.
- ~~Variant count~~ — decided 2026-11-10: on CPU (the L4 quota was denied), 3 candidates, all
  returned ranked; on a GPU, generate 5 candidates and return the best 3
  (`serving.n_candidates` / `n_variants`; decisions.md 2026-11-10).
- The M2.10 branch (shared prompt template) needs merging before serving can use the training
  prompt. It also edits `model_client.py`. This work does not wait for it: it builds on `main`,
  keeps the remote code next to the existing `local` code, and whichever branch lands second
  rebases (a small conflict in one import and one call).
- ~~IAM setup rights~~ — resolved 2026-11-08: Frank granted Nate `roles/run.admin` (plus
  `artifactregistry.writer` and `iam.serviceAccountUser`); `testIamPermissions` confirms
  `run.services.setIamPolicy` and `storage.buckets.setIamPolicy`. Nate runs the one-time setup.

**Left to the builder**: exact CPU / memory / concurrency / timeouts within the bounds above, the
Ollama image version, file layout inside `src/model_server/`, token-caching details, Makefile
target names, whether the remote client reuses or refactors the `local` code.
