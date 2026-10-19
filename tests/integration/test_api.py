"""
Integration tests for api_service (plan M2.13 / M3.10).

Scope: the HTTP contract the frontend relies on -- /health, /v1/generate with
MODEL_MODE=stub, request validation, and how scores are attached and sorted.
No scorer model is loaded here (DATA_ROOT points at an empty folder); scoring is
exercised with a fake scorer so the test does not depend on trained data.
Run: uv run pytest tests/integration/test_api.py -q
"""

import pytest
from fastapi.testclient import TestClient

from api_service import model_client, scoring
from api_service.main import app
from shared.schemas import Brief, Script

BRIEF = {
    "product": "Glow serum",
    "product_details": "Vitamin C serum for dull skin. Under $25.",
    "target_audience": "college students, 18-24",
    "tone": "playful",
    "length_s": 30,
    "optimize_for": "shares",
}


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("STORAGE_MODE", "local")
    monkeypatch.setenv("DATA_ROOT", str(tmp_path))  # empty -> no scorer model
    monkeypatch.setenv("MODEL_MODE", "stub")
    with TestClient(app) as c:  # `with` runs the startup (lifespan) code
        yield c


# ---- 1. endpoints -----------------------------------------------------------
def test_health_reports_generator_and_missing_scorer(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "model": "stub", "scorer": None}


def test_generate_returns_three_valid_unscored_variants(client):
    r = client.post("/v1/generate", json=BRIEF)
    assert r.status_code == 200
    body = r.json()
    assert body["model"] == "stub" and body["scorer"] is None
    assert [v["id"] for v in body["variants"]] == ["A", "B", "C"]
    for v in body["variants"]:
        Script.model_validate(v["script"])  # the frontend renders exactly this shape
        assert v["score"] is None


@pytest.mark.parametrize("patch", [
    {"optimize_for": "saves"},      # not a metric the scorer predicts
    {"tone": "custom"},             # custom tone without tone_custom
    {"product": ""},                # product is required
    {"length_s": 45},               # only 15 / 30 / 60
    {"unknown_field": 1},           # extra fields are rejected
])
def test_generate_rejects_invalid_briefs(client, patch):
    assert client.post("/v1/generate", json={**BRIEF, **patch}).status_code == 422


def test_unimplemented_model_mode_is_501(client, monkeypatch):
    monkeypatch.setenv("MODEL_MODE", "remote")
    r = client.post("/v1/generate", json=BRIEF)
    assert r.status_code == 501
    assert "stub" in r.json()["detail"]


# ---- 2. stub generator ------------------------------------------------------
@pytest.mark.parametrize("length", [15, 30, 60])
def test_stub_scripts_fit_the_requested_length(length):
    for script in model_client.generate(Brief(**{**BRIEF, "length_s": length})):
        assert script.hook.start_s == 0
        assert script.scenes[0].start_s == script.hook.end_s
        for a, b in zip(script.scenes, script.scenes[1:]):
            assert a.end_s == pytest.approx(b.start_s)
        assert script.cta.end_s == script.estimated_duration_s == length


# ---- 3. scoring and ordering ------------------------------------------------
class FakeScorer:
    """Stands in for scorer.score.EngagementScorer: score = hook length / 100."""

    metric_names = ("likes", "comments", "shares")

    def score_script(self, script, weights):
        s = min(len(script.hook.text) / 100, 1.0)
        return {"score": s, "percentiles": {m: s for m in self.metric_names}}


def test_variants_are_sorted_best_first_and_labelled_from_A():
    brief = Brief(**BRIEF)
    scripts = model_client.generate(brief)
    variants = scoring.build_variants(scripts, brief, FakeScorer())
    scores = [v.score.score for v in variants]
    assert scores == sorted(scores, reverse=True)
    assert [v.id for v in variants] == ["A", "B", "C"]
    # weights follow optimize_for: shares gets the largest share
    w = variants[0].score.weights
    assert w["shares"] > w["likes"] and w["shares"] > w["comments"]


# ---- 4. scorer failures fall back to unscored variants ----------------------
@pytest.mark.parametrize("env", [
    {"STORAGE_MODE": "gcs", "GCS_BUCKET": ""},       # data_path() raises: no bucket
    {"CONFIG_PATH": "does/not/exist.yaml"},           # load_config() raises
])
def test_api_starts_unscored_when_the_scorer_cannot_be_located(env, monkeypatch):
    monkeypatch.setenv("MODEL_MODE", "stub")
    monkeypatch.delenv("SCORER_VERSION", raising=False)  # so the config is read
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    with TestClient(app) as c:  # startup must not raise
        assert c.get("/health").json()["scorer"] is None
        assert c.post("/v1/generate", json=BRIEF).status_code == 200


class BrokenScorer(FakeScorer):
    """Loads fine, fails at predict time (e.g. a pickle from another sklearn version)."""

    def score_script(self, script, weights):
        raise AttributeError("'TfidfVectorizer' object has no attribute '_tfidf'")


class DriftedScorer(FakeScorer):
    """Trained on targets that no longer match schemas.Metric."""

    metric_names = ("likes", "comments", "saves")


@pytest.mark.parametrize("scorer", [BrokenScorer(), DriftedScorer()])
def test_scoring_failure_returns_unscored_variants_in_generation_order(scorer):
    brief = Brief(**BRIEF)
    scripts = model_client.generate(brief)
    variants = scoring.build_variants(scripts, brief, scorer)
    assert [v.id for v in variants] == ["A", "B", "C"]
    assert [v.script for v in variants] == scripts
    assert all(v.score is None for v in variants)


def test_generate_reports_no_scorer_when_scoring_fails(client):
    client.app.state.scorer, client.app.state.scorer_version = BrokenScorer(), "v1"
    r = client.post("/v1/generate", json=BRIEF)
    assert r.status_code == 200
    body = r.json()
    assert body["scorer"] is None  # the response must not claim scores it does not have
    assert all(v["score"] is None for v in body["variants"])
