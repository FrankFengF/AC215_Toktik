# Deploying ScriptCue on Cloud Run (M3.7–M3.9) and GKE (M5.2)

How the three services are built, deployed, checked, rolled back and paid for. Web and API also
run on Kubernetes: [Kubernetes on GKE](#kubernetes-on-gke-m52) at the end. Every command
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

[`.github/workflows/deploy.yml`](../.github/workflows/deploy.yml) puts every merge into `main`
that changes the app live on GKE, with no one building or deploying by hand:

```
merge into main
  -> ci-gate     wait for this commit's CI runs (api, pipeline, frontend, model_server,
                 system, k8s); stop unless every one that ran passed
  -> build-*     build and push only the images the merge changed, tagged with the commit
  -> deploy-gke  k8s/render.py + kubectl apply -k (as `make k8s-deploy`), wait for the rollout,
                 run tests/deployed against the Ingress; on any failure, roll back
```

| Files changed | Image pushed | GKE rollout |
|---|---|---|
| `src/api_service/`, `src/scorer/`, `src/shared/`, `config/pipeline.yaml` | `api_service:<sha>` | yes |
| `src/frontend/` | `frontend:k8s-<sha>` (same-origin bundle, as `make k8s-push-web`) | yes |
| `k8s/` | none (the services keep the images they run) | yes |
| `src/model_server/` | `model_server:<sha>` (several GB; Cloud Run, deployed by hand) | no |

A service the merge did not touch keeps the image it runs: the job reads that tag from the
cluster. By hand: Actions > deploy > Run workflow, then `api+web`, `api`, `web`, `deploy-only`
(re-apply the manifests) or `model` (build the model image after changing `serving.model`).

**Nothing untested is deployed.** `ci-gate` waits for the CI workflows of the same commit (the
ones whose path filters did not match never start) and stops if any of them did not succeed; its
summary links every CI run. Branch protection cannot do this here: GitHub does not enforce it on
a private repository of a free account. After a flaky failure, re-run the failed CI job, then
the deploy. Other workflows on `main` (retraining) are not waited for.

**Checked live, rolled back on failure.** After `kubectl rollout status`, the smoke tests
(`tests/deployed`) run against the Ingress address: the configured model and scorer are loaded,
one real generate through the private model server (~1.5 cents), a 422 for a bad brief, the
model server refuses callers without a token, and the page is served. If the rollout or a test
fails, `kubectl rollout undo` puts each deployment this run changed back on its previous
revision. The run's summary lists the images, the deploy result and any rollback; the `gke`
environment (repository > Environments) shows the deploy history with the live URL.

**One-time setup** (needs IAM admin on the project; done 2026-12-06):

1. `make cd-setup`: creates the `github-deployer` service account (Artifact Registry writer,
   GKE developer, read on the bucket for the model GGUF) and a Workload Identity Federation
   provider that only GitHub Actions of `FrankFengF/AC215_Toktik` can use. No key is created.
   For the GKE job it also needs `run.developer` (to read the model server's URL) and
   `iam.serviceAccountUser` on `scriptcue-api` (the pods run as it).
2. GitHub > Settings > Secrets and variables > Actions > **Variables**: add the two values it
   prints, `GCP_WIF_PROVIDER` and `GCP_DEPLOY_SA`.
3. The cluster's own one-time setup: `make k8s-cluster` and `make k8s-iam` (below).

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

## Kubernetes on GKE (M5.2)

Web and API also run on a GKE Autopilot cluster, behind one public address. The model server
stays the private Cloud Run service above and is called the same way, with the `scriptcue-api`
service account's ID token (decisions.md, 2026-12-06 rows). Names come from the `k8s:` section of
[`config/pipeline.yaml`](../config/pipeline.yaml); the manifests are in [`k8s/`](../k8s/).

```
browser ──> https://scriptcue.duckdns.org/  (or http://<static IP>/)
              Ingress = Google external Application Load Balancer, certificate by Google
              ├── /v1 /health /docs /openapi.json ──> Service api-service ──> API pods (:9000)
              └── everything else ──────────────────> Service web ─────────> web pods (:3000)
API pods (Kubernetes SA api-service = GCP SA scriptcue-api, Workload Identity)
   ├──> scriptcue-model on Cloud Run (private)   ID token, as from Cloud Run
   └──> gs://scriptcue-ac215/scorer/v1-vertex/   the scorer, read at startup
```

| File | What it holds |
|---|---|
| `k8s/base/` | Namespace `scriptcue`; Deployments, Services and probes for `api-service` and `web`; the API's ConfigMap; the API's Kubernetes service account |
| `k8s/overlays/gke/` | Ingress, its HTTPS certificate `certificate.yaml` (Google-managed, for `k8s.domain`), BackendConfig (load balancer timeout 900 s, health check `/health`), real generator (`MODEL_MODE=remote`), scorer from the bucket, autoscaler `hpa.yaml` (API 1–5 pods at 60% CPU, `k8s.hpa` in the config) |
| `k8s/overlays/kind/` | the same objects on a local kind cluster: compose images, mock generator, NodePorts on localhost:3000 and :9000 |
| `k8s/render.py` | writes this deploy's values (image tags, model server URL, static IP, domain, GCP service account) into the git-ignored `k8s/.generated/gke/` |
| `k8s/load/score.json` | the request `make k8s-load` sends: one real script for `/v1/score` |

**First time** (~10 min; needs the Cloud Run setup above, which created the service accounts):

```bash
make k8s-cluster    # GKE API, Autopilot cluster, global static IP, kubectl context (Editor is enough)
make k8s-iam        # the project OWNER, once: image pulls and logs for the nodes, Workload Identity
```

`k8s-iam` changes three IAM policies, which needs `setIamPolicy` (Owner; Editor, `run.admin` and
`artifactregistry.writer` lack it):

1. The nodes run as the Compute Engine default service account, which has no roles in this
   project. It gets `artifactregistry.reader` on the `scriptcue` repository (without it every pod
   stops at `ErrImagePull` with a 403) and `container.defaultNodeServiceAccount` (node logs and
   metrics).
2. Workload Identity: the Kubernetes service account `api-service` may act as `scriptcue-api`.
   Without it the API starts with no GCP identity: no scorer (variants come unscored) and
   `model_ready: false`.

Then `make k8s-deploy` (or restart the API pods: `kubectl -n scriptcue rollout restart
deployment/api-service`).

**The name** (`k8s.domain`, free): sign in at [duckdns.org](https://www.duckdns.org) (GitHub or
Google), add the subdomain `scriptcue` and set its IP to the static IP (`gcloud compute addresses
describe scriptcue-ip --global --format='value(address)'`). Google's certificate needs a name; it
is never issued for a bare IP. Once the name resolves (`dig +short scriptcue.duckdns.org`), the
certificate goes from `Provisioning` to `Active` in 15–60 min (`kubectl -n scriptcue get
managedcertificate`) and Google renews it. http is not redirected to https (decisions.md,
2026-12-09).

**Deploy** (images tagged with the commit, like Cloud Run):

```bash
make push-api       # the API image, the same one Cloud Run runs
make k8s-push-web   # the web image for one origin (VITE_API_URL empty: calls /v1/... on its own address)
make k8s-deploy     # render the overlay, kubectl apply -k, wait for the pods; prints the address
make k8s-status     # deployments, pods, services, ingress, autoscaler
```

The first time, the load balancer needs a few minutes after `k8s-deploy` before the address
answers (404 or 502 until then), and https needs the certificate (up to an hour, see above).

**Scale (M5.3; commands, logs and measurements in [ms5/scaling/](ms5/scaling/)):**

- By hand: `make k8s-scale N=5`, then `make k8s-scale N=1`. Each prints the API pods before and
  after; Autopilot adds capacity for new pods by itself. A new pod takes traffic about 80 s later
  (scorer loaded, then the load balancer's health check; the pod's readiness gate shows `1/1`).
- Load: `make k8s-load C=16 T=120` sends 16 parallel `/v1/score` requests for 2 minutes with `ab`
  (ApacheBench). `/v1/score` is CPU work in the API pods, has no per-IP limit and does not call the
  model server. ab counts responses of a different length as "Failed requests (Length)"; the
  bodies differ in `latency_ms`, so only a `Non-2xx responses` line means real errors.
- Automatically: the autoscaler adds API pods while their average CPU is above 60% of the 1-CPU
  request, up to 5, and removes them after 2 minutes of low CPU. Watch it with
  `kubectl -n scriptcue get hpa,pods -w`. A count set by hand holds until those 2 minutes have
  passed; `make k8s-scale N=0` still stops the API (an autoscaler leaves 0 alone).

**Roll back:** `kubectl -n scriptcue rollout undo deployment/api-service` (or `deployment/web`)
goes back to the previous ReplicaSet; `make k8s-deploy GIT_COMMIT=<sha>` redeploys the images of
an older commit.

**Try the manifests locally** with kind (Kubernetes in Docker, lecture 19); stop `make app` first,
it uses the same ports:

```bash
make kind-up kind-deploy    # then http://localhost:3000 (mock generator, no scorer)
make kind-down
```

**Cost.** Autopilot bills the pods' requests while they run: the API pod 1 vCPU / 3 GiB, the web
pod 0.25 vCPU / 0.5 GiB, about $0.07/h together, plus the load balancer's forwarding rule, about
$0.03/h: roughly $2.5 a day. The cluster fee is inside GKE's free tier for one cluster. Five API
pods (the scaling demo, or the autoscaler under load) cost about $0.3/h more while they run. `make k8s-down` deletes the
cluster and releases the IP (it asks first).

| Symptom | Cause and fix |
|---|---|
| The address gives 404 or 502 right after the first deploy | the load balancer and its health checks are still being set up; wait a few minutes, `make k8s-status` |
| A generate ends with a 502 after 30 s | the BackendConfig is not attached: the annotation on Service `api-service` (`k8s/overlays/gke`) |
| `/health` shows `model_ready: false` with a 403 or a token error, and variants come unscored | Workload Identity: the `iam.workloadIdentityUser` binding (`make k8s-iam`, by the owner) or the annotation on the `api-service` service account; then restart the API pods |
| Every visitor gets 429 at once | the API takes the wrong `X-Forwarded-For` entry: `PROXY_ENTRIES_AFTER_CLIENT=1` in the API's ConfigMap |
| Pods stop at `ErrImagePull` / `ImagePullBackOff`, "403 Forbidden" from the registry | the nodes' service account cannot read Artifact Registry: `make k8s-iam` (owner) |
| kubectl: "gke-gcloud-auth-plugin not found" | `gcloud components install gke-gcloud-auth-plugin` |
| Right after a deploy the page (or the API) gives 502 for a minute or two while the other answers | a pod landed in a zone the load balancer had not served before: GKE counts it ready before that zone's endpoint group is attached to the load balancer. It clears by itself; the CD's smoke tests wait for both `/health` and `/` first |
| https://scriptcue.duckdns.org fails (connection reset or certificate error) while http://\<static IP\> answers | the certificate is not `Active`: `kubectl -n scriptcue describe managedcertificate scriptcue-cert`. `Provisioning`: wait up to an hour; `FailedNotVisible`: the name does not resolve to the static IP (`dig +short scriptcue.duckdns.org`), fix the IP at duckdns.org |
| The autoscaler shows `cpu: <unknown>/60%` | normal for the first minute after the API starts; it stays unknown while the Deployment is at 0 replicas |
