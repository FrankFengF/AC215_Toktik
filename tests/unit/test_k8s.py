"""
test_k8s.py - the Kubernetes manifests in k8s/ and the deploy overlay k8s/render.py writes (M5.2)

Purpose: The manifests must agree with config/pipeline.yaml and the Dockerfiles (namespace,
         service account, ports), give every container resources and probes, send the API's
         paths to the API and the rest to the page, and keep Google's load balancer from cutting
         a 60-100 s generate. The Ingress serves https with a Google certificate for k8s.domain.
         The overlay render.py writes for a deploy must carry this commit's images, the model
         server's URL, the GCP service account, the static IP and the domain. The CD's GKE job
         must wait for both backends behind the Ingress, then smoke-test the https address. With
         kubectl installed (it is on GitHub's runners), every overlay must also render.
Inputs:  k8s/, config/pipeline.yaml, src/api_service/Dockerfile, src/frontend/nginx.conf,
         .github/workflows/deploy.yml
Outputs: pytest results
Run:     uv run pytest -q tests/unit/test_k8s.py
"""

import importlib.util
import re
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

from shared.config import load_config

ROOT = Path(__file__).resolve().parents[2]
K8S = ROOT / "k8s"
CFG = load_config()

# k8s/render.py is a script, not a package: load it by path
_spec = importlib.util.spec_from_file_location("k8s_render", K8S / "render.py")
render = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(render)


def docs(path: Path) -> list[dict]:
    return [d for d in yaml.safe_load_all(path.read_text()) if d]


def one(objs: list[dict], kind: str, name: str | None = None) -> dict:
    found = [o for o in objs if o["kind"] == kind and (name is None or o["metadata"]["name"] == name)]
    assert len(found) == 1, f"expected one {kind} {name or ''}, found {len(found)}"
    return found[0]


BASE = docs(K8S / "base" / "namespace.yaml") + docs(K8S / "base" / "api.yaml") + docs(K8S / "base" / "web.yaml")
GKE = docs(K8S / "overlays" / "gke" / "ingress.yaml") + docs(K8S / "overlays" / "gke" / "backendconfig.yaml")


# ---- 1. the base agrees with the config and the images ------------------------------
def test_names_match_the_config():
    ns = CFG["k8s"]["namespace"]
    assert one(BASE, "Namespace")["metadata"]["name"] == ns
    for folder in ("base", "overlays/gke"):
        assert yaml.safe_load((K8S / folder / "kustomization.yaml").read_text())["namespace"] == ns
    ksa = CFG["k8s"]["api_service_account"]
    assert one(BASE, "ServiceAccount")["metadata"]["name"] == ksa
    api = one(BASE, "Deployment", "api-service")
    assert api["spec"]["template"]["spec"]["serviceAccountName"] == ksa


def test_container_ports_match_the_images():
    api_port = int(re.search(r'"--port", "(\d+)"', (ROOT / "src/api_service/Dockerfile").read_text())[1])
    web_port = int(re.search(r"listen (\d+);", (ROOT / "src/frontend/nginx.conf").read_text())[1])
    for name, port in (("api-service", api_port), ("web", web_port)):
        container = one(BASE, "Deployment", name)["spec"]["template"]["spec"]["containers"][0]
        assert container["ports"][0]["containerPort"] == port
        assert one(BASE, "Service", name)["spec"]["ports"][0]["port"] == port


@pytest.mark.parametrize("name", ["api-service", "web"])
def test_every_container_has_resources_and_probes(name):
    container = one(BASE, "Deployment", name)["spec"]["template"]["spec"]["containers"][0]
    assert {"cpu", "memory"} <= set(container["resources"]["requests"])
    assert container["resources"]["limits"]["memory"] == container["resources"]["requests"]["memory"]
    assert "readinessProbe" in container and "livenessProbe" in container


# ---- 2. the GKE overlay ------------------------------------------------------------------
def test_ingress_sends_the_api_paths_to_the_api_and_the_rest_to_the_page():
    paths = {p["path"]: p["backend"]["service"]["name"]
             for p in one(GKE, "Ingress")["spec"]["rules"][0]["http"]["paths"]}
    assert paths == {"/v1": "api-service", "/health": "api-service", "/docs": "api-service",
                     "/openapi.json": "api-service", "/": "web"}


def test_load_balancer_waits_as_long_as_the_api_does():
    serving = CFG["serving"]
    timeout = one(GKE, "BackendConfig")["spec"]["timeoutSec"]
    assert timeout == serving["api_service"]["timeout_s"]
    assert timeout > serving["request_timeout_s"]  # one model call fits, retries included
    assert one(GKE, "BackendConfig")["spec"]["healthCheck"]["requestPath"] == "/health"


def test_api_autoscaler_follows_the_config():
    kust = yaml.safe_load((K8S / "overlays" / "gke" / "kustomization.yaml").read_text())
    assert "hpa.yaml" in kust["resources"]
    hpa = one(docs(K8S / "overlays" / "gke" / "hpa.yaml"), "HorizontalPodAutoscaler", "api-service")
    target = hpa["spec"]["scaleTargetRef"]
    assert (target["kind"], target["name"]) == ("Deployment", "api-service")
    want = CFG["k8s"]["hpa"]
    assert hpa["spec"]["minReplicas"] == want["min_replicas"] >= 1  # 0 would stop the API
    assert hpa["spec"]["maxReplicas"] == want["max_replicas"] > want["min_replicas"]
    [metric] = hpa["spec"]["metrics"]
    assert metric["resource"]["name"] == "cpu"
    assert metric["resource"]["target"] == {"type": "Utilization",
                                            "averageUtilization": want["cpu_percent"]}
    # utilization is measured against the pod's CPU request, so the API must have one
    api = one(BASE, "Deployment", "api-service")["spec"]["template"]["spec"]["containers"][0]
    assert "cpu" in api["resources"]["requests"]


def test_ingress_serves_https_with_a_google_managed_certificate():
    kust = yaml.safe_load((K8S / "overlays" / "gke" / "kustomization.yaml").read_text())
    assert "certificate.yaml" in kust["resources"]
    cert = one(docs(K8S / "overlays" / "gke" / "certificate.yaml"), "ManagedCertificate")
    annotations = one(GKE, "Ingress")["metadata"]["annotations"]
    assert annotations["networking.gke.io/managed-certificates"] == cert["metadata"]["name"]
    # Google issues certificates for a domain name only, never for the bare static IP
    domain = CFG["k8s"]["domain"]
    assert "." in domain and not re.fullmatch(r"[\d.]+", domain)


def test_gke_overlay_uses_the_real_generator_behind_the_load_balancer():
    kust = yaml.safe_load((K8S / "overlays" / "gke" / "kustomization.yaml").read_text())
    literals = kust["configMapGenerator"][0]["literals"]
    assert {"MODEL_MODE=remote", "STORAGE_MODE=gcs", "PROXY_ENTRIES_AFTER_CLIENT=1"} <= set(literals)


# ---- 3. the overlay for one deploy --------------------------------------------------------
REGISTRY = "us-central1-docker.pkg.dev/scriptcue-ac215/scriptcue"
MODEL_URL = "https://scriptcue-model-example.a.run.app"


def write_deploy_overlay(out: Path) -> dict:
    kust = render.build_kustomization(CFG, out_dir=str(out), registry=REGISTRY, commit="abc1234",
                                      project="scriptcue-ac215", bucket="scriptcue-ac215",
                                      model_url=MODEL_URL)
    render.write_kustomization(kust, str(out))
    return yaml.safe_load((out / "kustomization.yaml").read_text())


def test_deploy_overlay_carries_this_deploys_values(tmp_path):
    kust = write_deploy_overlay(tmp_path / "gke")
    assert (tmp_path / "gke" / kust["resources"][0]).resolve() == (K8S / "overlays" / "gke").resolve()
    tags = {i["name"]: f'{i["newName"]}:{i["newTag"]}' for i in kust["images"]}
    assert tags == {"scriptcue/api_service": f"{REGISTRY}/api_service:abc1234",
                    "scriptcue/frontend": f"{REGISTRY}/frontend:k8s-abc1234"}
    literals = set(kust["configMapGenerator"][0]["literals"])
    assert {f"MODEL_SERVER_URL={MODEL_URL}", "GIT_COMMIT=abc1234",
            f"SCORER_VERSION={CFG['serving']['scorer_version']}"} <= literals
    patches = "\n".join(p["patch"] for p in kust["patches"])
    assert "scriptcue-api@scriptcue-ac215.iam.gserviceaccount.com" in patches
    assert f"value: {CFG['k8s']['static_ip']}" in patches


def test_deploy_overlay_keeps_the_running_image_of_a_service_it_did_not_rebuild(tmp_path):
    # CD (deploy.yml) rebuilds only what a merge changed; the other service keeps its tag
    render.main(["--out", str(tmp_path), "--registry", REGISTRY, "--commit", "abc1234",
                 "--project", "scriptcue-ac215", "--model-url", MODEL_URL,
                 "--web-tag", "k8s-0000000"])
    kust = yaml.safe_load((tmp_path / "kustomization.yaml").read_text())
    tags = {i["name"]: i["newTag"] for i in kust["images"]}
    assert tags == {"scriptcue/api_service": "abc1234", "scriptcue/frontend": "k8s-0000000"}


def test_deploy_overlay_needs_the_model_servers_https_url(tmp_path):
    with pytest.raises(SystemExit):
        render.main(["--out", str(tmp_path), "--registry", REGISTRY, "--commit", "abc1234",
                     "--project", "scriptcue-ac215", "--model-url", "http://localhost:8080"])


def test_cd_waits_for_both_backends_before_the_smoke_tests():
    # A pod in a zone the load balancer has not served yet counts as ready before the load
    # balancer reaches it (2026-12-08: the page gave 502 while /health answered), so the CD
    # waits for the page as well as the API before it runs tests/deployed.
    jobs = yaml.safe_load((ROOT / ".github" / "workflows" / "deploy.yml").read_text())["jobs"]
    [step] = [s for s in jobs["deploy-gke"]["steps"] if s.get("name", "").startswith("Smoke tests")]
    wait = step["run"].split("pytest")[0]
    assert '"$URL/health"' in wait
    assert '"$URL/"' in wait


def test_cd_smoke_tests_the_https_address_people_open():
    # the smoke tests go through the domain and its certificate, as a visitor does
    jobs = yaml.safe_load((ROOT / ".github" / "workflows" / "deploy.yml").read_text())["jobs"]
    steps = jobs["deploy-gke"]["steps"]
    [cfg] = [s for s in steps if s.get("id") == "cfg"]
    assert "domain" in cfg["run"].split("; do")[0]  # read from the k8s: section like the rest
    [address] = [s for s in steps if s.get("id") == "address"]
    assert "url=https://" in address["run"]


# ---- 4. everything renders (needs kubectl) ---------------------------------------------
needs_kubectl = pytest.mark.skipif(shutil.which("kubectl") is None, reason="kubectl not installed")


def kustomize(path: Path) -> list[dict]:
    out = subprocess.run(["kubectl", "kustomize", str(path)], check=False, capture_output=True,
                         text=True)
    assert out.returncode == 0, out.stderr
    return [d for d in yaml.safe_load_all(out.stdout) if d]


@needs_kubectl
@pytest.mark.parametrize("folder", ["base", "overlays/kind", "overlays/gke"])
def test_every_overlay_renders(folder):
    objs = kustomize(K8S / folder)
    assert all(o["metadata"].get("namespace") == CFG["k8s"]["namespace"]
               for o in objs if o["kind"] != "Namespace")


@needs_kubectl
def test_deploy_overlay_renders_with_the_registry_images(tmp_path):
    write_deploy_overlay(tmp_path / "gke")
    objs = kustomize(tmp_path / "gke")
    images = {c["image"] for o in objs if o["kind"] == "Deployment"
              for c in o["spec"]["template"]["spec"]["containers"]}
    assert images == {f"{REGISTRY}/api_service:abc1234", f"{REGISTRY}/frontend:k8s-abc1234"}
    sa = one(objs, "ServiceAccount")
    assert sa["metadata"]["annotations"]["iam.gke.io/gcp-service-account"].startswith("scriptcue-api@")
    # the certificate is for the configured domain, in the Ingress's namespace
    cert = one(objs, "ManagedCertificate")
    assert cert["spec"]["domains"] == [CFG["k8s"]["domain"]]
    assert cert["metadata"]["namespace"] == one(objs, "Ingress")["metadata"]["namespace"]
