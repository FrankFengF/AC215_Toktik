# Automated retraining and the validation gate (M5.5)

New data or new training code on `main` retrains the scorer on Vertex AI, a gate decides
whether the result is good enough, and only a scorer that passes is deployed to the API.

```
push to main (data pointer or training code)
  -> GitHub Actions: .github/workflows/retrain.yml
       build + push preprocess:<commit>, scorer:<commit>
       submit the Vertex AI pipeline and wait
            preprocess -> train scorer (W&B) -> evaluate gate
  -> gate passes: copy scorer/<run_tag>/ to scorer/production/,
                  restart the API on Cloud Run and on GKE (it loads production/ at startup)
     gate fails:  the Actions job fails; nothing is deployed
```

## What starts a run

| Trigger | Why |
|---|---|
| `data/raw/*.dvc` changes on `main` | new or changed raw data (DVC pointer, M2.12) |
| `src/preprocess/**`, `src/scorer/**`, `src/shared/**` | the code that builds features or trains the model |
| `src/workflow/**`, `src/with-config.Dockerfile`, `config/pipeline.yaml` | the pipeline, the image wrapper and the config (hyperparameters, gate) |
| Actions > retrain > Run workflow | by hand; `sample` (default on) is a 500-row smoke run with no gate and no deploy; untick it for a full run |

`src/shared/` and `config/pipeline.yaml` are also used by the API and the generator, so some
runs follow changes that do not touch the scorer. That is deliberate: a run costs well under
$1 of Vertex CPU time, and on unchanged data it retrains the same scorer, which the gate passes
and the API loads as before. Only one retrain runs at a time; a second push waits for the
first instead of cancelling it.

## The gate

Thresholds live in `config/pipeline.yaml` under `retrain:`. All apply to the **test** split of
the selected model (`metrics.json`, written by `train_scorer.py`):

| Check | Threshold | Why |
|---|---|---|
| `rand_pair` (primary metric) | ≥ 0.55 | clearly above chance (0.5); decisions.md 2026-11-03 |
| `wc_pair` (within-creator) | ≥ 0.50 | the model must not rank videos of one creator worse than chance |
| no regression | `rand_pair` ≥ served scorer − 0.02 | compared with `scorer/production/`, the scorer the API serves; today a copy of `v1-vertex` (test `rand_pair` 0.612), so a new one needs ≥ 0.592 |

A failed check raises in the `evaluate gate` step; the Vertex run and the Actions job fail and
list each check that failed. Every run shows val/test `rand_pair`, `wc_pair` and the baseline
value in the run's Metrics panel.

## Deployment

- `scorer/production/` is the served scorer: `config/pipeline.yaml` sets
  `serving.scorer_version: production`, so `make deploy-api` and the workflow deploy the same
  thing and a manual deploy never undoes a promotion.
- A passing run copies `scorer/<run_tag>/` there (`model.joblib`, `metrics.json`,
  `manifest.json`) and writes `production/PROMOTED_FROM` with the run tag. Every run keeps its
  own `scorer/<run_tag>/`, so nothing is lost.
- The workflow then restarts every copy of the API, which loads the new model at startup:
  - Cloud Run `scriptcue-api`: a new revision with `SCORER_VERSION=production` and the label
    `scorer=<run_tag>`.
  - GKE (M5.2): `kubectl rollout restart deployment/api-service` in namespace `scriptcue` of
    cluster `scriptcue`; its ConfigMap already sets `SCORER_VERSION` from
    `serving.scorer_version`. The rollout replaces pods one by one, so the API stays up.
  - Either step is skipped when its service, cluster or deployment does not exist.
- `GET /v1/models` reports `scorer: production`; `PROMOTED_FROM` (and the Cloud Run revision
  label) say which run it is.
- The generator is not part of this workflow. The served model is zero-shot
  `qwen3.5:2b-q4_K_M` (decisions.md 2026-12-06); the SFT model trains on a Colab A100 (the
  project has no A100 quota) and would be deployed by hand (docs/deploy.md).

Rollback to the previous scorer, e.g. `v1-vertex`:

```bash
gcloud storage rsync gs://scriptcue-ac215/scorer/v1-vertex gs://scriptcue-ac215/scorer/production \
  --delete-unmatched-destination-objects
echo v1-vertex | gcloud storage cp - gs://scriptcue-ac215/scorer/production/PROMOTED_FROM
gcloud run services update scriptcue-api --region us-central1 --update-labels scorer=v1-vertex
```

Or route traffic back to the previous revision:
`gcloud run services update-traffic scriptcue-api --region us-central1 --to-revisions=<old>=100`.

## One-time setup

The workflow logs in to GCP with **Workload Identity Federation**: GCP trusts GitHub's OIDC
token for this repo only (pool `github`, provider `github-repo`) and lets it act as
`github-deployer@scriptcue-ac215.iam.gserviceaccount.com`, the account CD also uses.
No key file and no GitHub secret, in line with "no key files" in [setup.md](setup.md).
The workflow reads both names from the repo variables `GCP_WIF_PROVIDER` and `GCP_DEPLOY_SA`
(Settings > Secrets and variables > Actions > Variables).
For retraining and deploying, `github-deployer` needs:

- `roles/artifactregistry.writer` (push the stage images; already there for CD)
- `roles/aiplatform.user` (submit the pipeline)
- `roles/iam.serviceAccountUser` on `scriptcue-pipeline@` (the pipeline runs as that account,
  which already reads and writes the bucket and the W&B secret)
- `roles/storage.objectAdmin` on the bucket (copy the scorer to `scorer/production/`)
- `roles/container.developer` (restart the API on GKE; already there for CD)
- `roles/run.developer` and `roles/iam.serviceAccountUser` on `scriptcue-api@` (update the API;
  it runs as that account)

Added on top of the CD setup, once, by a project owner:

```bash
gcloud services enable iamcredentials.googleapis.com sts.googleapis.com --project scriptcue-ac215
SA=github-deployer@scriptcue-ac215.iam.gserviceaccount.com
gcloud projects add-iam-policy-binding scriptcue-ac215 \
  --member=serviceAccount:$SA --role=roles/aiplatform.user
gcloud iam service-accounts add-iam-policy-binding \
  scriptcue-pipeline@scriptcue-ac215.iam.gserviceaccount.com \
  --member=serviceAccount:$SA --role=roles/iam.serviceAccountUser
gcloud storage buckets add-iam-policy-binding gs://scriptcue-ac215 \
  --member=serviceAccount:$SA --role=roles/storage.objectAdmin
gcloud projects add-iam-policy-binding scriptcue-ac215 \
  --member=serviceAccount:$SA --role=roles/run.developer
gcloud iam service-accounts add-iam-policy-binding \
  scriptcue-api@scriptcue-ac215.iam.gserviceaccount.com \
  --member=serviceAccount:$SA --role=roles/iam.serviceAccountUser
```

Then, once, start `scorer/production/` from the scorer served today and point the API at it
(needs storage write and Cloud Run admin, e.g. a team member's own login):

```bash
gcloud storage rsync gs://scriptcue-ac215/scorer/v1-vertex gs://scriptcue-ac215/scorer/production
echo v1-vertex | gcloud storage cp - gs://scriptcue-ac215/scorer/production/PROMOTED_FROM
gcloud run services update scriptcue-api --region us-central1 \
  --update-env-vars SCORER_VERSION=production --update-labels scorer=v1-vertex
```

## Run it by hand

The same steps from a laptop or the VM: README, "Vertex AI pipeline (M3.6)".

## Tests

`tests/unit/test_workflow.py`: the gate reads its thresholds from the config, fails on each
check (floor and regression), skips them on sample runs; the retrain workflow triggers on the
data pointers and training code only, waits for the gate, and promotes and deploys only after
it (never on a sample run); the API serves `production`. Nothing touches GCP.
