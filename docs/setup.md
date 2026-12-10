# Setup (M2.1 / M2.2)

How the ScriptCue cloud environment was built and how a team member gets a working environment.
Teammate onboarding guide: shared separately in the team chat (not tracked in this repo).

## 1. What exists (created 2026-10-12)

| Resource | Value | Purpose |
|---|---|---|
| GCP project | `scriptcue-ac215` (org `frankfeng1202-org`) | Everything below lives here |
| Billing | Free-trial billing account until 2026-12-09, then the Billing Account for Education (course credit) | Credits; the trial credit expired 2026-12-09 |
| Region / zone | `us-central1` / `us-central1-a` | Widest GPU availability |
| GCS bucket | `gs://scriptcue-ac215` (uniform bucket-level access) | Versioned data, models, eval reports |
| Artifact Registry | `us-central1-docker.pkg.dev/scriptcue-ac215/scriptcue` | Docker images for Vertex AI / Cloud Run |
| Service account | `scriptcue-pipeline@scriptcue-ac215.iam.gserviceaccount.com` | Identity of pipeline code (no key files) |
| VM | `scriptcue-dev`, e2-standard-4, Ubuntu 22.04, 100 GB, OS Login | Shared dev / pipeline machine |
| GitHub | `github.com/FrankFengF/AC215_Toktik` | Code |

Enabled APIs: Compute Engine, Cloud Storage, Artifact Registry, Vertex AI, Cloud Run, Cloud Logging, Secret Manager.

Service-account roles: `storage.objectAdmin`, `aiplatform.user`, `artifactregistry.writer`,
`logging.logWriter`, `secretmanager.secretAccessor`.
Team member roles: `editor`, `compute.osAdminLogin` (sudo on the VM).

## 2. Recreate from scratch (admin, in Cloud Shell)

```bash
export PROJECT=scriptcue-ac215 REGION=us-central1 ZONE=us-central1-a BUCKET=scriptcue-ac215 \
       SA=scriptcue-pipeline@scriptcue-ac215.iam.gserviceaccount.com
gcloud config set project $PROJECT

gcloud services enable compute.googleapis.com storage.googleapis.com artifactregistry.googleapis.com \
  aiplatform.googleapis.com run.googleapis.com logging.googleapis.com secretmanager.googleapis.com

gcloud storage buckets create gs://$BUCKET --location=$REGION --uniform-bucket-level-access
gcloud artifacts repositories create scriptcue --repository-format=docker --location=$REGION

gcloud iam service-accounts create scriptcue-pipeline --display-name="ScriptCue pipeline"
for r in roles/storage.objectAdmin roles/aiplatform.user roles/artifactregistry.writer \
         roles/logging.logWriter roles/secretmanager.secretAccessor; do
  gcloud projects add-iam-policy-binding $PROJECT --member=serviceAccount:$SA --role=$r --condition=None -q
done

gcloud compute instances create scriptcue-dev --zone=$ZONE --machine-type=e2-standard-4 \
  --image-family=ubuntu-2204-lts --image-project=ubuntu-os-cloud --boot-disk-size=100GB \
  --service-account=$SA --scopes=cloud-platform --metadata=enable-oslogin=TRUE
```

Add a team member (`EMAIL` = the Google account they use for the console):

```bash
for r in roles/editor roles/compute.osAdminLogin; do
  gcloud projects add-iam-policy-binding $PROJECT --member=user:EMAIL --role=$r --condition=None -q
done
```

If this fails with `allowedPolicyMemberDomains`: IAM & Admin → Organization Policies →
"Domain restricted sharing" → override for this project → Allow All.

VM system setup (once, by admin, on the VM):

```bash
sudo apt-get update && sudo apt-get install -y git make
curl -fsSL https://get.docker.com | sudo sh
sudo groupadd -f team && sudo mkdir -p /srv/scriptcue && sudo chgrp team /srv/scriptcue && sudo chmod 2775 /srv/scriptcue
```

## 3. Per-member setup (each person, on the VM)

```bash
gcloud compute ssh scriptcue-dev --zone=us-central1-a      # from laptop or Cloud Shell
sudo usermod -aG docker,team $USER                          # then exit and ssh in again
curl -LsSf https://astral.sh/uv/install.sh | sh && source ~/.local/bin/env && uv python install 3.11
curl -fsSL https://claude.ai/install.sh | bash
gcloud auth configure-docker us-central1-docker.pkg.dev -q
ssh-keygen -t ed25519 -N "" -f ~/.ssh/id_ed25519 && cat ~/.ssh/id_ed25519.pub   # add to GitHub
git config --global user.name "Your Name" && git config --global user.email "you@example.com"
git clone git@github.com:FrankFengF/AC215_Toktik.git && cd AC215_Toktik
cp .env.example .env && uv sync && uv run pytest -q
uv run dvc pull                                             # tracked data -> ./data (~330 MB)
```

Verify: `docker run --rm hello-world`, `gcloud storage ls gs://scriptcue-ac215`, `uv run dvc status`
("Data and pipelines are up to date"), `claude --version`. How the data is versioned and how to
publish a new version: README, "Data versioning".

## 4. Authentication model (no key files)

- **On the VM**: code and containers authenticate as `scriptcue-pipeline` through the VM metadata
  server. Nothing to configure.
- **On a laptop**: `gcloud auth application-default login` once; mount
  `~/.config/gcloud/application_default_credentials.json` into containers and set
  `GOOGLE_APPLICATION_CREDENTIALS` to the mounted path.

## 5. Cost rules

- Stop the VM when nobody uses it (check `who` first — it is shared):
  `gcloud compute instances stop scriptcue-dev --zone=us-central1-a`
- Running e2-standard-4 ≈ $0.13/h; a stopped VM still pays for its 100 GB disk.
- GPU: billing was upgraded and Compute Engine and Vertex training L4 quota granted
  (2026-10-26); the Cloud Run L4 request was denied (2026-11-10), so serving runs on CPU.
- After the course: `make k8s-down` deletes the GKE cluster, and
  `gcloud run services delete scriptcue-web scriptcue-api scriptcue-model --region us-central1`
  removes the Cloud Run services. The bucket keeps the data and models.
