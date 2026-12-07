# Deploying ScriptCue on Cloud Run (M3.7–M3.9)

How the three services are built, deployed, checked, rolled back and paid for. Every command
here is a `make` target; sizes, the model, the variant counts and the scorer version come from
the `serving:` section of [`config/pipeline.yaml`](../config/pipeline.yaml), and the project and
region from `.env`. Design and trade-offs: [`docs/ms3/serving_design.md`](ms3/serving_design.md);
decisions: [`docs/decisions.md`](decisions.md) (2026-11-10 rows).

## What runs where

```
browser ──> scriptcue-web    public   nginx + the built React app             (src/frontend/)
   │
   └──────> scriptcue-api    public   FastAPI: /v1/generate, /v1/score, ...   (src/api_service/)
               │  ID token of the scriptcue-api service account
               └──> scriptcue-model   private  Ollama + qwen3.5:2b-q4_K_M      (src/model_server/)
            scorer v1-vertex read from gs://scriptcue-ac215/scorer/v1-vertex/
```

| Service | Access | Service account and roles | Size (config) | Billing |
|---|---|---|---|---|
| `scriptcue-web` | public | `scriptcue-web`: none | 1 vCPU, 512 MiB, max 2 | per request |
| `scriptcue-api` | public | `scriptcue-api`: `run.invoker` on `scriptcue-model`, `storage.objectViewer` on the bucket | 2 vCPU, 4 GiB, max 3 | per request |
| `scriptcue-model` | private (`--no-allow-unauthenticated`) | `scriptcue-model`: none | CPU: 8 vCPU, 8 GiB, max 2 (with a GPU: 1 L4, 4 vCPU, 16 GiB, max 1) | per request on CPU, per instance with a GPU |

All three scale to zero (`min_instances: 0`). Live URLs:

- App: https://scriptcue-web-389187412016.us-central1.run.app
- API: https://scriptcue-api-389187412016.us-central1.run.app (OpenAPI docs at `/docs`)

Cloud Run also answers on an older URL per service (`https://<service>-zhtzjt6mea-uc.a.run.app`);
both work, and the API's CORS list allows the frontend on both.

![Cloud Run overview on 2026-11-11: the three services in us-central1, and instances over the last
7 days](ms3/screenshots/cloud_run_services.jpg)

## Before the first deploy

- `gcloud auth login` with your own account (`roles/editor` is enough for deploys). The one-time
  IAM setup needs `roles/run.admin` (Nate has it).
- `gcloud auth configure-docker us-central1-docker.pkg.dev` once on the machine that pushes images.
- Public services need `allUsers` bindings, which the org's "Domain restricted sharing" policy
  can block; it is overridden for this project ([`docs/setup.md`](setup.md)).

## Build and push the images

Images are tagged with the commit (`<image>:<short sha>`), so each Cloud Run revision can be
traced to its code. Build on an amd64 machine for the model server and the API (the API's torch
layer is very slow under emulation on a Mac); the frontend builds natively on a Mac.

```bash
# on the dev VM, from a copy of the commit (no .git there, so pass the sha):
git archive --format=tar.gz -o /tmp/code.tgz HEAD                 # on your laptop
gcloud compute instances start scriptcue-dev --zone=us-central1-a
gcloud compute scp /tmp/code.tgz scriptcue-dev:/tmp/ --zone=us-central1-a
gcloud compute ssh scriptcue-dev --zone=us-central1-a --command='mkdir -p ~/build && tar -xzf /tmp/code.tgz -C ~/build && cd ~/build && make push-api GIT_COMMIT=<sha>'
gcloud compute instances stop scriptcue-dev --zone=us-central1-a  # always stop it afterwards

# on a laptop:
make push-web
```

`make push-model` needs `uv` to read the model tag from the config; on a machine without it,
run the two commands that `make -n push-model` prints. With layers cached, the API rebuild takes
under a minute on the VM; the first build of each image takes 5–10 minutes.

## Continuous deployment (M5)

[`.github/workflows/deploy.yml`](../.github/workflows/deploy.yml) builds and pushes the images on
every merge into `main`, so nobody builds on the dev VM any more. It builds only what the merge
changed:

| Files changed | Image pushed |
|---|---|
| `src/api_service/`, `src/scorer/`, `src/shared/`, `config/pipeline.yaml` | `api_service:<sha>` |
| `src/frontend/` | `frontend:<sha>` |
| `src/model_server/` | `model_server:<sha>` (several GB; also on request, below) |

The tags are the same `<registry>/<image>:<short sha>` as `make push-*`. To build by hand, or the
model image after changing `serving.model`: Actions > deploy > Run workflow, pick the services.
Each run lists the pushed images in its summary.

**Nothing untested is deployed.** The first job, `ci-gate`, waits for the CI workflows that run
on the same commit (`api`, `pipeline`, `frontend`, `model_server`, `system`; the ones whose path
filters did not match never start) and stops the deploy if any of them did not succeed. Its
summary links every CI run. Branch protection cannot do this here: GitHub does not enforce it on
a private repository of a free account. After a flaky failure, re-run the failed CI job, then
re-run the deploy. Other workflows on `main` (retraining) are not waited for. The rollout to GKE (`kubectl set image`, `rollout
status`, `tests/deployed`, `rollout undo` on failure) is added as a last job once the cluster and
its manifests exist.

**One-time setup** (needs IAM admin on the project):

1. `make cd-setup`: creates the `github-deployer` service account (Artifact Registry writer,
   GKE developer, read on the bucket for the model GGUF) and a Workload Identity Federation
   provider that only GitHub Actions of `FrankFengF/AC215_Toktik` can use. No key is created.
2. GitHub > Settings > Secrets and variables > Actions > **Variables**: add the two values it
   prints, `GCP_WIF_PROVIDER` and `GCP_DEPLOY_SA`.
3. Optional: `API_PUBLIC_URL`, the API address baked into the frontend. Unset = the Cloud Run
   API; set it to the GKE address once the app is served from there.
4. Optional: GitHub > Settings > Branches, protect `main` (not enforced on a private repository of a free account; the `ci-gate` job is what stops an untested deploy).

If keyless login is not possible, a JSON key of `github-deployer` in the secret `GCP_SA_KEY` works
too (used only when the two variables are unset).

## Deploy

First time, in this order (the IAM setup needs the model service to exist, the API needs the
model's URL, the frontend's bundle needs the API's URL):

```bash
make deploy-model     # private model server
make deploy-setup     # one-time: service accounts + the three bindings; re-runnable
make deploy-api       # public API, CORS for the frontend's two URLs
make deploy-web       # public frontend, prints its URL
make monitoring-setup # log-based metrics + dashboard (docs/monitoring.md)
```

Later: `make deploy` redeploys all three from images tagged with the current commit. To deploy
one service at the commit its image was built from, pass the tag: `make deploy-api GIT_COMMIT=<sha>`.

| You changed | Rebuild | Redeploy |
|---|---|---|
| `src/api_service/` or `src/scorer/` inference code | `push-api` | `deploy-api` |
| `config/pipeline.yaml` (it is baked into the API image) | `push-api` | `deploy-api` |
| `serving.model` | `push-model`, `push-api` | `deploy-model`, then `deploy-api` |
| Cloud Run sizes, `n_candidates` | — (`n_candidates` also needs `push-api`) | `deploy-model` / `deploy-api` |
| `src/frontend/` | `push-web` | `deploy-web` |

**CPU or GPU.** The model server runs on CPU (`serving.model_server.gpu: 0`): 8 vCPU,
`num_thread: 8` (all vCPUs decode; Ollama alone uses half), 3 candidates per brief, 60–100 s per
brief, request-based billing. With `gpu: 1` the same image and `make deploy-model` deploy it on
one L4 (instance-based billing, as Cloud Run requires); then also set `cpu: 4`, `memory: 16Gi`,
`max_instances: 1`, `num_thread: null` and `n_candidates: 5`, and run `push-api` + `deploy-api`
(the counts are baked into the API image). The L4 needs the Cloud Run quota "Total Nvidia L4 GPU
allocation without zonal redundancy" in `us-central1`; the request of 2026-11-10 was denied
(decisions.md).

## Check a deploy

```bash
make test-deployed    # 9 smoke tests against the live URLs: models and scorer as configured,
                      # one real generate (~1.5 min on CPU), score, 422, private model server (403),
                      # frontend served with the API's URL baked in, CORS from both frontend URLs
curl -s https://scriptcue-api-389187412016.us-central1.run.app/v1/models
```

## Roll back

Cloud Run keeps every revision; traffic can be moved back without rebuilding anything:

```bash
gcloud run revisions list --service=scriptcue-api --region=us-central1
gcloud run services update-traffic scriptcue-api --region=us-central1 --to-revisions=<revision>=100
```

A later `make deploy-api` sends 100% of traffic to the new revision again.

## Cost

| Item | Cost |
|---|---|
| Web and API, and the model server on CPU | CPU and memory are billed only while a request runs; idle instances cost nothing. One brief keeps the 8 vCPU model server busy ~80 s, ~650 vCPU-seconds or about 1.5 cents; the monthly free tier covers a few hundred. All tests so far stayed inside it |
| Model server on an L4 (when the quota exists) | ~$1/h while an instance exists (GPU ~$0.67/h + CPU + memory), **idle minutes included** until it scales to zero (up to ~15 min after the last request). `max_instances: 1` caps it at ~$25/day |
| Artifact Registry | ~6 GB of images, ~$0.6/month; delete old tags after the milestone |
| Logging, log-based metrics, dashboard | inside the free allotments |
| Dev VM | ~$3/day while running, its 100 GB disk ~$4/month even when stopped |

Watch the *Active instances* and *Billable instance time* tiles of the dashboard
([`docs/monitoring.md`](monitoring.md)). Protections: `max_instances` on every service, the
per-IP limit on `/v1/generate` (`serving.generate_per_ip_per_min`), and a budget alert on the
billing account (set by the account owner).

**Before a live demo**, keep one model instance warm so the first brief does not wait for a
cold start, and undo it afterwards (on CPU the idle instance is billed at Cloud Run's lower
idle rate; on a GPU it costs ~$1/h for as long as it is set):

```bash
gcloud run services update scriptcue-model --region=us-central1 --min-instances=1
gcloud run services update scriptcue-model --region=us-central1 --min-instances=0
```

## When something fails

| Symptom | Cause and fix |
|---|---|
| `deploy-model`: "You do not have quota for using GPUs without zonal redundancy" | the L4 quota is 0; request it (IAM & Admin → Quotas, the quota above), or deploy on CPU (`gpu: 0`) |
| `/health` shows `model_ready: false` with a 403 | the API's service account lacks `run.invoker` on `scriptcue-model`: `make deploy-setup` |
| Browser console: CORS error | the page's URL is not in the API's `CORS_ORIGINS`: `make deploy-api` (it adds both frontend URLs) |
| First request after a while takes much longer | cold starts: the API loads the scorer at startup (~25 s), the model server loads the model (~10 s); see the *startup latency* tile |
| 429 "too many scripts requested" | the per-IP limit (10 generates per minute); wait for `Retry-After` |
| 502 with "Ollama error 429: Rate exceeded" (model server busy) | every model server instance was full and Cloud Run refused a candidate, even after the API's two retries. Raise `serving.model_server.max_instances` or lower `n_candidates`, then `deploy-model` |
| `deploy-api` warns "Setting IAM policy failed" | you lack `run.admin`; the existing public binding is kept, the deploy still succeeded |
| gcloud prints Python 3.9 warnings | the local gcloud's Python; harmless |
