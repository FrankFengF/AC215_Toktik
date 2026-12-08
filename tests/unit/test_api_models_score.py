"""
test_api_models_score.py - GET /v1/models and POST /v1/score (plan M3.8), no model files.

Purpose: /v1/models must report what is actually served (generator, variant count, scorer,
         code version); /v1/score must give exactly the score /v1/generate attaches to the
         same script, validate its body, and say 503 when there is no usable scorer.
         The scorer is a stand-in (score = hook length / 100), as in tests/integration.
Inputs:  config/pipeline.yaml (serving section); an empty DATA_ROOT, so no real scorer loads
Outputs: pytest results
Run:     uv run pytest -q tests/unit/test_api_models_score.py
"""

import pytest
from fastapi.testclient import TestClient

from api_service import model_client
from api_service.main import app
from shared.config import load_config
from shared.schemas import Brief, Script

SERVING = load_config()["serving"]
BRIEF = {"product": "Glow serum", "product_details": "Vitamin C serum. Under $25.",
         "target_audience": "college students", "tone": "playful", "length_s": 30,
         "optimize_for": "shares"}
SCRIPT = model_client.generate(Brief(**BRIEF), n=1)[0].model_dump()  # a mock Script


class FakeScorer:
    """Stands in for scorer.score.EngagementScorer: score = hook length / 100."""

    metric_names = ("likes", "comments", "shares")

    def score_script(self, script, weights):
        s = min(len(script.hook.text) / 100, 1.0)
        return {"score": s, "percentiles": {m: s for m in self.metric_names}}


class BrokenScorer(FakeScorer):
    """Loads, then fails at predict time (e.g. a pickle from another sklearn version)."""

    def score_script(self, script, weights):
        raise AttributeError("'TfidfVectorizer' object has no attribute '_tfidf'")


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("STORAGE_MODE", "local")
    monkeypatch.setenv("DATA_ROOT", str(tmp_path))  # empty -> no scorer model
    monkeypatch.setenv("MODEL_MODE", "mock")
    monkeypatch.setenv("GIT_COMMIT", "abc1234def")
    with TestClient(app) as c:
        yield c


def with_scorer(client, scorer, version="v1-test"):
    client.app.state.scorer, client.app.state.scorer_version = scorer, version
    return client


# ---- 1. GET /v1/models ----------------------------------------------------------
def test_models_reports_the_mock_deploy_without_a_scorer(client):
    r = client.get("/v1/models")
    assert r.status_code == 200
    assert r.json() == {"model_mode": "mock", "model": "mock", "model_ready": True,
                        "n_candidates": SERVING["n_candidates"],
                        "n_variants": SERVING["n_variants"], "scorer": None,
                        "scorer_metrics": [], "git_commit": "abc1234"}  # short sha


def test_models_reports_the_loaded_scorer(client):
    body = with_scorer(client, FakeScorer()).get("/v1/models").json()
    assert body["scorer"] == "v1-test"
    assert body["scorer_metrics"] == ["likes", "comments", "shares"]


def test_models_in_remote_mode_reports_the_served_model_tag(tmp_path, monkeypatch):
    monkeypatch.setenv("STORAGE_MODE", "local")
    monkeypatch.setenv("DATA_ROOT", str(tmp_path))
    monkeypatch.setenv("MODEL_MODE", "remote")
    monkeypatch.setenv("MODEL_SERVER_URL", "https://scriptcue-model-123.us-central1.run.app")
    monkeypatch.setattr(model_client, "prepare", lambda: {"ready": True, "detail": None})
    with TestClient(app) as c:
        body = c.get("/v1/models").json()
    assert body["model_mode"] == "remote"
    assert body["model"] == SERVING["model"]  # the tag baked into the model_server image


# ---- 2. POST /v1/score ----------------------------------------------------------
def test_score_without_a_scorer_is_503(client):
    r = client.post("/v1/score", json={"script": SCRIPT, "optimize_for": "shares"})
    assert r.status_code == 503
    assert "no scorer model is loaded" in r.json()["detail"]


def test_score_with_a_failing_scorer_is_503(client):
    r = with_scorer(client, BrokenScorer()).post("/v1/score", json={"script": SCRIPT})
    assert r.status_code == 503
    assert "failed" in r.json()["detail"]


def test_score_equals_what_generate_attaches_to_the_same_script(client):
    with_scorer(client, FakeScorer())
    generated = client.post("/v1/generate", json=BRIEF).json()
    for variant in generated["variants"]:
        r = client.post("/v1/score", json={"script": variant["script"],
                                           "optimize_for": BRIEF["optimize_for"]})
        assert r.status_code == 200
        body = r.json()
        assert body["score"] == variant["score"]
        assert body["scorer"] == generated["scorer"] == "v1-test"


# ---- 2b. /v1/generate: n_candidates generated, the best n_variants returned -------
def test_generate_returns_the_best_variants_of_all_candidates(client, monkeypatch):
    seen = []
    real = model_client.generate
    monkeypatch.setattr(model_client, "generate",
                        lambda brief, n, **kw: seen.extend(real(brief, n)) or seen[-n:])
    scorer = FakeScorer()
    body = with_scorer(client, scorer).post("/v1/generate", json=BRIEF).json()

    assert len(seen) == SERVING["n_candidates"] and body["candidates"] == SERVING["n_candidates"]
    assert [v["id"] for v in body["variants"]] == ["A", "B", "C"][:SERVING["n_variants"]]
    all_scores = sorted((scorer.score_script(s, None)["score"] for s in seen), reverse=True)
    assert [v["score"]["score"] for v in body["variants"]] == all_scores[:SERVING["n_variants"]]


def test_unscored_generate_keeps_the_first_variants_in_generation_order(client, monkeypatch):
    seen = []
    real = model_client.generate
    monkeypatch.setattr(model_client, "generate",
                        lambda brief, n, **kw: seen.extend(real(brief, n)) or seen[-n:])
    body = client.post("/v1/generate", json=BRIEF).json()  # no scorer in this client
    kept = [Script.model_validate(v["script"]) for v in body["variants"]]
    assert kept == seen[:SERVING["n_variants"]]


def test_fewer_valid_candidates_than_variants_returns_them_all(client, monkeypatch):
    one = model_client.generate(Brief(**BRIEF), n=1)
    monkeypatch.setattr(model_client, "generate", lambda brief, n, **kw: one)  # 4 of 5 failed
    body = with_scorer(client, FakeScorer()).post("/v1/generate", json=BRIEF).json()
    assert body["candidates"] == 1 and len(body["variants"]) == 1


@pytest.mark.parametrize("metric", ["likes", "comments", "shares"])
def test_score_weights_follow_optimize_for(client, metric):
    body = with_scorer(client, FakeScorer()).post(
        "/v1/score", json={"script": SCRIPT, "optimize_for": metric}).json()
    weights = body["score"]["weights"]
    assert max(weights, key=weights.get) == metric


def test_score_defaults_to_shares(client):
    body = with_scorer(client, FakeScorer()).post("/v1/score", json={"script": SCRIPT}).json()
    weights = body["score"]["weights"]
    assert max(weights, key=weights.get) == "shares"


def broken_timing(script):
    script["scenes"][0]["end_s"] = script["scenes"][0]["start_s"] - 1  # ends before it starts
    return script


@pytest.mark.parametrize("body", [
    {"script": {**SCRIPT, "hook": None}},                     # hook is required
    {"script": broken_timing(dict(SCRIPT, scenes=[dict(s) for s in SCRIPT["scenes"]]))},
    {"script": {**SCRIPT, "scenes": []}},                     # at least one scene
    {"script": SCRIPT, "optimize_for": "saves"},              # not a metric the scorer predicts
    {"script": SCRIPT, "brief": BRIEF},                       # extra fields are rejected
    {"optimize_for": "shares"},                               # no script at all
])
def test_score_rejects_invalid_bodies(client, body):
    # validation runs before the scorer check, so a scorer need not be loaded
    assert client.post("/v1/score", json=body).status_code == 422


# ---- 3. both endpoints are in the generated API docs ------------------------------
def test_openapi_documents_the_new_endpoints(client):
    paths = client.get("/openapi.json").json()["paths"]
    assert {"/health", "/v1/models", "/v1/generate", "/v1/score"} <= set(paths)
    # error codes are listed in /docs, not only described in prose
    assert {"200", "422", "503"} <= set(paths["/v1/score"]["post"]["responses"])
    assert {"200", "422", "501", "502"} <= set(paths["/v1/generate"]["post"]["responses"])


# ---- loading the scorer at startup (GKE: Workload Identity may not be ready yet) ----------
def test_load_scorer_retries_a_load_that_raised(monkeypatch):
    from api_service import scoring

    calls, waits = [], []

    def flaky_exists(path):
        calls.append(path)
        if len(calls) < 3:
            raise RuntimeError("Invalid Credentials, 401")  # what gcsfs raised on GKE
        return False  # third attempt reaches the bucket: no model there

    monkeypatch.setenv("SCORER_LOAD_ATTEMPTS", "4")
    monkeypatch.setenv("SCORER_LOAD_RETRY_S", "2")
    monkeypatch.setattr(scoring, "exists", flaky_exists)
    assert scoring.load_scorer(sleep=waits.append) == (None, None)
    assert len(calls) == 3 and waits == [2.0, 2.0]


def test_load_scorer_tries_once_by_default(monkeypatch):
    from api_service import scoring

    calls = []

    def failing_exists(path):
        calls.append(path)
        raise RuntimeError("no credentials")

    monkeypatch.delenv("SCORER_LOAD_ATTEMPTS", raising=False)
    monkeypatch.setattr(scoring, "exists", failing_exists)
    assert scoring.load_scorer(sleep=lambda s: pytest.fail("must not wait")) == (None, None)
    assert len(calls) == 1
