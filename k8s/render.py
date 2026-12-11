"""
render.py - write this deploy's GKE overlay (M5.2)

Purpose: k8s/overlays/gke holds what the cluster needs and never changes between deploys. This
         writes a small overlay on top of it with the values that do: the image tags of this
         commit, the private model server's URL, the scorer version, the GCP service account the
         API runs as (Workload Identity), the name of the static IP the Ingress uses and the
         domain its HTTPS certificate is for. Keeping them out of the committed YAML means no
         project ID, URL or tag is hard-coded there.
Inputs:  config/pipeline.yaml (k8s: and serving: sections); values from the Makefile:
         --registry, --commit, --project, --bucket, --model-url; from CD (deploy.yml):
         --api-tag / --web-tag, the image a service keeps when this deploy did not rebuild it
Outputs: <out>/kustomization.yaml (git-ignored), applied with `kubectl apply -k <out>`
Run:     make k8s-deploy
         (by hand: uv run python k8s/render.py --out k8s/.generated/gke \
            --registry us-central1-docker.pkg.dev/scriptcue-ac215/scriptcue --commit abc1234 \
            --project scriptcue-ac215 --model-url https://scriptcue-model-....run.app)
"""

import argparse
import os
import sys

import yaml

# so `shared` can be imported when running from the repo root, as in the other stages
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from shared.config import load_config

HERE = os.path.dirname(os.path.abspath(__file__))
GKE_OVERLAY = os.path.join(HERE, "overlays", "gke")
HEADER = "# Written by k8s/render.py for one deploy (make k8s-deploy). Do not edit; never committed.\n"


# ---- 1. the overlay, as a dict ----------------------------------------------------
def build_kustomization(cfg: dict, *, out_dir: str, registry: str, commit: str, project: str,
                        bucket: str, model_url: str, api_tag: str | None = None,
                        web_tag: str | None = None) -> dict:
    """The kustomization for one deploy, on top of k8s/overlays/gke. By default both images
    are this commit's; api_tag / web_tag keep a service on another tag (CD rebuilds only the
    services a merge changed, so the other one stays on the image it runs)."""
    k8s, serving = cfg["k8s"], cfg["serving"]
    api_gsa = f"scriptcue-api@{project}.iam.gserviceaccount.com"  # created by make deploy-setup
    return {
        "apiVersion": "kustomize.config.k8s.io/v1beta1",
        "kind": "Kustomization",
        # a path relative to this file, as kustomize requires; realpath because kustomize
        # resolves symlinks (on a Mac /tmp is /private/tmp)
        "resources": [os.path.relpath(os.path.realpath(GKE_OVERLAY), os.path.realpath(out_dir))],
        # the images push-api and k8s-push-web pushed for this commit
        "images": [
            {"name": "scriptcue/api_service", "newName": f"{registry}/api_service",
             "newTag": api_tag or commit},
            {"name": "scriptcue/frontend", "newName": f"{registry}/frontend",
             "newTag": web_tag or f"k8s-{commit}"},
        ],
        # the same environment the API gets on Cloud Run (Makefile deploy-api)
        "configMapGenerator": [{
            "name": "api-config",
            "behavior": "merge",
            "literals": [
                f"MODEL_SERVER_URL={model_url}",
                f"GCS_BUCKET={bucket}",
                f"SCORER_VERSION={serving['scorer_version']}",
                f"GIT_COMMIT={commit}",
                f"GCP_PROJECT={project}",
            ],
        }],
        "patches": [
            # Workload Identity: the pods' Kubernetes SA acts as the scriptcue-api GCP SA
            _annotate("ServiceAccount", k8s["api_service_account"],
                      "iam.gke.io/gcp-service-account", api_gsa),
            # the Ingress takes the reserved global static IP (make k8s-cluster)
            _annotate("Ingress", "scriptcue",
                      "kubernetes.io/ingress.global-static-ip-name", k8s["static_ip"]),
            # Google's HTTPS certificate is for the public name (k8s.domain)
            {"target": {"kind": "ManagedCertificate", "name": "scriptcue-cert"},
             "patch": Block(yaml.safe_dump(
                 [{"op": "replace", "path": "/spec/domains", "value": [k8s["domain"]]}],
                 sort_keys=False))},
        ],
    }


def _annotate(kind: str, name: str, key: str, value: str) -> dict:
    """A JSON patch that adds one annotation to one object. "/" in the key is written "~1"."""
    path = "/metadata/annotations/" + key.replace("~", "~0").replace("/", "~1")
    ops = [{"op": "add", "path": path, "value": value}]
    if kind == "ServiceAccount":  # base gives the SA no annotations yet: create the map first
        ops = [{"op": "add", "path": "/metadata/annotations", "value": {key: value}}]
    return {"target": {"kind": kind, "name": name},
            "patch": Block(yaml.safe_dump(ops, sort_keys=False))}


# ---- 2. write it ----------------------------------------------------------------------
class Block(str):
    """A string written as a YAML literal block (|), so the patches read like the YAML files."""


yaml.SafeDumper.add_representer(
    Block, lambda dumper, s: dumper.represent_scalar("tag:yaml.org,2002:str", s, style="|"))


def write_kustomization(kustomization: dict, out_dir: str) -> str:
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "kustomization.yaml")
    with open(path, "w") as f:
        f.write(HEADER)
        yaml.safe_dump(kustomization, f, sort_keys=False)
    return path


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    p.add_argument("--out", required=True, help="folder to write kustomization.yaml into")
    p.add_argument("--registry", required=True, help="Artifact Registry path of the images")
    p.add_argument("--commit", required=True, help="image tag = short git commit")
    p.add_argument("--project", required=True, help="GCP project ID")
    p.add_argument("--bucket", default="scriptcue-ac215", help="GCS bucket with the scorer")
    p.add_argument("--model-url", required=True, help="https URL of the private model server")
    p.add_argument("--api-tag", help="api_service image tag (default: --commit)")
    p.add_argument("--web-tag", help="frontend image tag (default: k8s-<commit>)")
    args = p.parse_args(argv)
    if not args.model_url.startswith("https://"):
        p.error(f"--model-url must be the model server's https URL, got {args.model_url!r}")
    out_dir = os.path.abspath(args.out)
    kustomization = build_kustomization(
        load_config(), out_dir=out_dir, registry=args.registry, commit=args.commit,
        project=args.project, bucket=args.bucket, model_url=args.model_url,
        api_tag=args.api_tag, web_tag=args.web_tag)
    print(f"wrote {write_kustomization(kustomization, out_dir)}")


if __name__ == "__main__":
    main()
