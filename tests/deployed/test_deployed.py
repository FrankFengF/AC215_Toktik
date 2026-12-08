"""
test_deployed.py - smoke tests against the deployed app, on Cloud Run (M3.8) or GKE (M5 CD).

Purpose: After `make deploy`, check the real deployment end to end: the public API is up and
         reports the configured model and scorer, scores a script, generates one brief
         through the private model server, rejects bad input, and the model server itself
         refuses a caller without run.invoker; the frontend is served, points at the API, and
         the API's CORS lets a browser on either frontend URL call it. Skipped unless
         SCRIPTCUE_API_URL is set, so `uv run pytest` on a laptop or in CI never calls the cloud.
Inputs:  env SCRIPTCUE_API_URL (the API's https URL), SCRIPTCUE_MODEL_URL, SCRIPTCUE_WEB_URL and
         SCRIPTCUE_WEB_ORIGINS (optional); config/pipeline.yaml (serving section)
Outputs: pytest results; prints the generate latency
Run:     make test-deployed        (fills both URLs from `gcloud run services describe`)
Cost:    one /v1/generate = serving.n_candidates model calls, ~80 s of the 8 vCPU model server
         (per-request billing, about 1.5 cents). On an L4 the GPU instance would then stay up
         (billed, ~$1/h) until Cloud Run scales it to zero.
"""

import json
import os
import urllib.error
import urllib.request

import pytest

from shared.config import load_config
from shared.schemas import GenerateResponse, ModelsResponse, ScoreResponse

API = os.getenv("SCRIPTCUE_API_URL", "").rstrip("/")
MODEL = os.getenv("SCRIPTCUE_MODEL_URL", "").rstrip("/")
WEB = os.getenv("SCRIPTCUE_WEB_URL", "").rstrip("/")
WEB_ORIGINS = [o.strip().rstrip("/") for o in os.getenv("SCRIPTCUE_WEB_ORIGINS", "").split(",") if o.strip()]
SERVING = load_config()["serving"]
pytestmark = pytest.mark.skipif(not API, reason="SCRIPTCUE_API_URL not set (run `make test-deployed`)")

BRIEF = {"product": "FrostBite cold brew", "product_details": "Ready in 10 seconds, no bitterness",
         "target_audience": "college students", "tone": "playful", "length_s": 30,
         "optimize_for": "shares"}


def call(method, url, body=None, timeout=60):
    """(status, parsed JSON body) for one request; HTTP errors are returned, not raised."""
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method=method,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read() or b"null")
    except urllib.error.HTTPError as e:
        raw = e.read()
        try:
            return e.code, json.loads(raw)
        except ValueError:
            return e.code, raw.decode(errors="replace")


@pytest.fixture(scope="module")
def generated():
    """One real generate for the whole module (the only expensive call)."""
    status, body = call("POST", f"{API}/v1/generate", BRIEF, timeout=SERVING["api_service"]["timeout_s"])
    assert status == 200, body
    print(f"\n/v1/generate latency: {body['latency_ms'] / 1000:.1f} s")
    return GenerateResponse.model_validate(body)


# ---- 1. the deployment is the one in config ---------------------------------------
def test_health_and_models_report_the_configured_model_and_scorer():
    status, health = call("GET", f"{API}/health")
    assert status == 200 and health["status"] == "ok"
    status, body = call("GET", f"{API}/v1/models")
    assert status == 200
    models = ModelsResponse.model_validate(body)
    assert models.model_mode == "remote"
    assert models.model == SERVING["model"]
    assert models.n_candidates == SERVING["n_candidates"]
    assert models.n_variants == SERVING["n_variants"]
    assert models.scorer == SERVING["scorer_version"]  # loaded from the bucket
    assert models.git_commit != "unknown"


def test_docs_are_served():
    status, spec = call("GET", f"{API}/openapi.json")
    assert status == 200
    assert {"/health", "/v1/models", "/v1/generate", "/v1/score"} <= set(spec["paths"])


# ---- 2. generate through the private model server -----------------------------------
def test_generate_returns_scored_variants_best_first(generated):
    assert len(generated.variants) == SERVING["n_variants"]
    assert SERVING["n_variants"] <= generated.candidates <= SERVING["n_candidates"]
    assert generated.model == SERVING["model"]
    assert generated.scorer == SERVING["scorer_version"]
    scores = [v.score.score for v in generated.variants]
    assert scores == sorted(scores, reverse=True)


def test_score_matches_the_score_generate_attached(generated):
    best = generated.variants[0]
    status, body = call("POST", f"{API}/v1/score",
                        {"script": best.script.model_dump(), "optimize_for": BRIEF["optimize_for"]})
    assert status == 200, body
    assert ScoreResponse.model_validate(body).score == best.score


# ---- 3. what must be refused --------------------------------------------------------
def test_invalid_brief_is_422_without_calling_the_model():
    status, _ = call("POST", f"{API}/v1/generate", {**BRIEF, "length_s": 45})
    assert status == 422


@pytest.mark.skipif(not MODEL, reason="SCRIPTCUE_MODEL_URL not set")
def test_model_server_refuses_callers_without_a_token():
    status, _ = call("GET", f"{MODEL}/api/tags")
    assert status in (401, 403)  # private: only scriptcue-api holds run.invoker


# ---- 4. the frontend ------------------------------------------------------------------
def fetch_text(url):
    with urllib.request.urlopen(url, timeout=30) as r:
        return r.status, r.read().decode(errors="replace")


@pytest.mark.skipif(not WEB, reason="SCRIPTCUE_WEB_URL not set")
def test_frontend_is_served_and_calls_this_api():
    status, html = fetch_text(WEB)
    assert status == 200 and '<div id="root">' in html
    bundle = html.split('src="')[1].split('"')[0]  # /assets/index-<hash>.js
    _, js = fetch_text(f"{WEB}{bundle}")
    # VITE_API_URL is baked in at build time, never the local default http://localhost:9000.
    # On Cloud Run it is the API's project-number URL (push-web). On GKE the page and the API
    # share the Ingress address, so it is empty and the bundle calls /v1/... on its own origin.
    if WEB != API:
        assert "https://scriptcue-api-" in js and ".run.app" in js
    assert "localhost:9000" not in js


@pytest.mark.skipif(not WEB_ORIGINS, reason="SCRIPTCUE_WEB_ORIGINS not set")
@pytest.mark.parametrize("origin", WEB_ORIGINS)
def test_cors_lets_the_frontend_call_the_api(origin):
    # what a browser sends before POST /v1/generate from the frontend's page
    req = urllib.request.Request(f"{API}/v1/generate", method="OPTIONS", headers={
        "Origin": origin, "Access-Control-Request-Method": "POST",
        "Access-Control-Request-Headers": "content-type"})
    with urllib.request.urlopen(req, timeout=30) as r:
        assert r.status == 200
        assert r.headers["Access-Control-Allow-Origin"] == origin

