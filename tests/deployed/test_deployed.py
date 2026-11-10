"""
test_deployed.py - smoke tests against the services deployed on Cloud Run (M3.8).

Purpose: After `make deploy`, check the real deployment end to end: the public API is up and
         reports the configured model and scorer, scores a script, generates one brief
         through the private model server, rejects bad input, and the model server itself
         refuses a caller without run.invoker. Skipped unless SCRIPTCUE_API_URL is set, so
         `uv run pytest` on a laptop or in CI never calls the cloud.
Inputs:  env SCRIPTCUE_API_URL (the API's https URL), SCRIPTCUE_MODEL_URL (optional, the model
         service's URL); config/pipeline.yaml (serving section)
Outputs: pytest results; prints the generate latency
Run:     make test-deployed        (fills both URLs from `gcloud run services describe`)
Cost:    one /v1/generate = serving.n_candidates model calls, seconds on the L4; the GPU
         instance then stays up (billed, ~$1/h) until Cloud Run scales it to zero.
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
