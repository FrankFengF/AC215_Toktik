"""
Integration tests for api_service (plan M2.13 / M3.10).

Scope: the HTTP contract the frontend relies on -- /health, /v1/generate with
MODEL_MODE=mock, request validation, and how scores are attached and sorted.
No scorer model is loaded here (DATA_ROOT points at an empty folder); scoring is
exercised with a fake scorer so the test does not depend on trained data.
Run: uv run pytest tests/integration/test_api.py -q
"""

import pytest
from fastapi.testclient import TestClient

from api_service import model_client, scoring
from api_service.main import _load_content_filter, app, script_blocked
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
    monkeypatch.setenv("MODEL_MODE", "mock")
    with TestClient(app) as c:  # `with` runs the startup (lifespan) code
        yield c


# ---- 1. endpoints -----------------------------------------------------------
def test_health_reports_generator_and_missing_scorer(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "model": "mock", "model_ready": True,
                        "model_detail": None, "scorer": None}


def test_generate_returns_three_valid_unscored_variants(client):
    r = client.post("/v1/generate", json=BRIEF)
    assert r.status_code == 200
    body = r.json()
    assert body["model"] == "mock" and body["scorer"] is None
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


@pytest.mark.parametrize("patch, category", [
    ({"product": "OnlyFans page"}, "sexual"),
    ({"product_details": "cheap c0caine"}, "hard_drugs"),
    ({"tone": "custom", "tone_custom": "heil hitler"}, "extremism"),
])
def test_generate_refuses_briefs_the_content_filter_blocks(client, patch, category):
    r = client.post("/v1/generate", json={**BRIEF, **patch})
    assert r.status_code == 422
    assert category in r.json()["detail"]


def test_generate_refuses_briefs_with_swearing(client):
    # the API blocks profanity, which the data pipeline only counts (config content_filter.api)
    r = client.post("/v1/generate", json={**BRIEF, "product": "fucking hell", "target_audience": "fuck"})
    assert r.status_code == 422
    assert "profanity" in r.json()["detail"]


def test_generate_allows_marketing_words_that_contain_a_term(client):
    # "kills" / "nude" are ordinary beauty-marketing words; "unisex" contains "sex"
    brief = {**BRIEF, "product_details": "Serum that kills dullness. Nude shade, unisex."}
    assert client.post("/v1/generate", json=brief).status_code == 200


# ---- 1b. what the model writes is screened too -------------------------------
MOCK_SCRIPT = model_client.generate(Brief(**BRIEF))[0]


def scripts_with(*voiceovers):
    """Mock scripts for BRIEF, each with the first scene's voiceover replaced."""
    out = []
    for vo in voiceovers:
        s = MOCK_SCRIPT.model_copy(deep=True)
        s.scenes[0].voiceover = vo
        out.append(s)
    return out


def fake_generate(scripts):
    """model_client.generate stand-in that returns these scripts."""
    return lambda brief, n=None, stats=None: [s.model_copy(deep=True) for s in scripts]


@pytest.mark.parametrize("field", ["hook", "shot", "voiceover", "on_screen_text", "cta", "hashtags"])
def test_every_text_field_of_a_script_is_screened(field):
    s = MOCK_SCRIPT.model_copy(deep=True)
    if field == "hook":
        s.hook.text = "Bored of normal sex?"
    elif field == "cta":
        s.cta.text = "Bored of normal sex?"
    elif field == "hashtags":
        s.hashtags = ["#serum", "#sexgoals"]
    else:
        setattr(s.scenes[-1], field, "Bored of normal sex?")
    assert script_blocked(_load_content_filter(), s) == ["suggestive"]
    assert script_blocked(_load_content_filter(), MOCK_SCRIPT) == []


def test_generate_drops_scripts_the_filter_blocks(client, monkeypatch):
    monkeypatch.setattr(model_client, "generate", fake_generate(
        scripts_with("Two drops a day.", "It's fucking hell.", "Glow all week.")))
    r = client.post("/v1/generate", json=BRIEF)
    assert r.status_code == 200
    body = r.json()
    # unscored, so generation order is kept; the blocked one is gone
    assert [v["script"]["scenes"][0]["voiceover"] for v in body["variants"]] == [
        "Two drops a day.", "Glow all week."]
    assert [v["id"] for v in body["variants"]] == ["A", "B"]
    assert body["candidates"] == 2


def test_generate_is_422_when_every_script_is_blocked(client, monkeypatch):
    monkeypatch.setattr(model_client, "generate", fake_generate(
        scripts_with("What the fuck.", "Watch my porn.", "Holy shit.")))
    r = client.post("/v1/generate", json=BRIEF)
    assert r.status_code == 422
    detail = r.json()["detail"]
    assert "profanity" in detail and "sexual" in detail and "rephrase" in detail
    assert "fuck" not in detail and "porn" not in detail  # categories only, never the words


def test_unknown_model_mode_is_501(client, monkeypatch):
    monkeypatch.setenv("MODEL_MODE", "vllm")  # not a backend (yet)
    r = client.post("/v1/generate", json=BRIEF)
    assert r.status_code == 501
    assert "mock, local, remote" in r.json()["detail"]


# ---- 2. MODEL_MODE=local (Ollama), with the HTTP call faked ----------------
VALID_JSON = model_client.generate(Brief(**BRIEF))[0].model_dump_json()  # a mock Script


def fake_ollama(*replies):
    """_ollama_chat stand-in returning the given raw texts in order (one variant at a time)."""
    it = iter(replies)
    return lambda *args, **kwargs: next(it)


def always(reply):
    """_ollama_chat stand-in for the parallel case: every call gets the same text."""
    return lambda *args, **kwargs: reply


def test_local_mode_returns_model_output(client, monkeypatch):
    monkeypatch.setenv("MODEL_MODE", "local")
    monkeypatch.setattr(model_client, "_ollama_chat", always(VALID_JSON))
    r = client.post("/v1/generate", json=BRIEF)
    assert r.status_code == 200
    assert r.json()["model"] == model_client.ollama_model()
    assert len(r.json()["variants"]) == 3


def test_local_mode_retries_an_invalid_output_once(monkeypatch):
    monkeypatch.setenv("MODEL_MODE", "local")
    monkeypatch.setattr(model_client, "_ollama_chat", fake_ollama("not json", VALID_JSON))
    assert len(model_client.generate(Brief(**BRIEF), n=1)) == 1


def test_local_mode_drops_a_variant_that_fails_twice(monkeypatch):
    monkeypatch.setenv("MODEL_MODE", "local")
    monkeypatch.setattr(model_client, "_ollama_chat", fake_ollama('{"hook": 1}', "{}"))
    with pytest.raises(model_client.ModelError):
        model_client.generate(Brief(**BRIEF), n=1)


def test_local_mode_with_no_valid_output_is_502(client, monkeypatch):
    monkeypatch.setenv("MODEL_MODE", "local")
    monkeypatch.setattr(model_client, "_ollama_chat", always("{}"))
    r = client.post("/v1/generate", json=BRIEF)
    assert r.status_code == 502
    assert "no valid Script" in r.json()["detail"]


def test_local_mode_without_ollama_is_502(client, monkeypatch):
    monkeypatch.setenv("MODEL_MODE", "local")
    monkeypatch.setenv("OLLAMA_URL", "http://127.0.0.1:9")  # nothing listens on port 9
    r = client.post("/v1/generate", json=BRIEF)
    assert r.status_code == 502
    assert "cannot reach Ollama" in r.json()["detail"]


# ---- 3. startup preparation of the local model (prepare), Ollama API faked ----
def fake_ollama_api(pulled, calls):
    """Stand-in for model_client._ollama: /api/tags lists `pulled`; records every call."""
    def _fake(path, body=None):
        calls.append(path)
        return {"models": [{"name": n} for n in pulled]} if path == "/api/tags" else {}
    return _fake


def test_prepare_local_loads_a_pulled_model(monkeypatch):
    monkeypatch.setenv("MODEL_MODE", "local")
    calls = []
    monkeypatch.setattr(model_client, "_ollama", fake_ollama_api([model_client.ollama_model()], calls))
    assert model_client.prepare() == {"ready": True, "detail": None}
    assert calls == ["/api/tags", "/api/generate"]  # checked, then loaded into memory


def test_prepare_local_reports_a_missing_model(monkeypatch):
    monkeypatch.setenv("MODEL_MODE", "local")
    calls = []
    monkeypatch.setattr(model_client, "_ollama", fake_ollama_api(["some-other-model:1b"], calls))
    status = model_client.prepare()
    assert status["ready"] is False and "make local-model" in status["detail"]
    assert calls == ["/api/tags"]  # nothing loaded


def test_prepare_local_without_ollama_does_not_raise(monkeypatch):
    monkeypatch.setenv("MODEL_MODE", "local")
    monkeypatch.setenv("OLLAMA_URL", "http://127.0.0.1:9")
    status = model_client.prepare()
    assert status["ready"] is False and "cannot reach Ollama" in status["detail"]


def test_health_reports_a_local_model_that_is_not_ready(tmp_path, monkeypatch):
    monkeypatch.setenv("STORAGE_MODE", "local")
    monkeypatch.setenv("DATA_ROOT", str(tmp_path))
    monkeypatch.setenv("MODEL_MODE", "local")
    monkeypatch.setenv("OLLAMA_URL", "http://127.0.0.1:9")
    with TestClient(app) as c:  # startup runs prepare(); the API must still come up
        body = c.get("/health").json()
    assert body["model"] == model_client.ollama_model()
    assert body["model_ready"] is False and "cannot reach Ollama" in body["model_detail"]


# ---- 4. mock generator (sample output) ---------------------------------------
@pytest.mark.parametrize("length", [15, 30, 60])
def test_mock_scripts_fit_the_requested_length(length):
    for script in model_client.generate(Brief(**{**BRIEF, "length_s": length})):
        assert script.hook.start_s == 0
        assert script.scenes[0].start_s == script.hook.end_s
        for a, b in zip(script.scenes, script.scenes[1:]):
            assert a.end_s == pytest.approx(b.start_s)
        assert script.cta.end_s == script.estimated_duration_s == length


def test_mock_output_follows_the_brief_options():
    """Each option visibly changes the sample output: tone -> hooks, metric -> CTA."""
    hooks = {tone: [s.hook.text for s in model_client.generate(Brief(**{**BRIEF, "tone": tone}))]
             for tone in ["playful", "informative", "emotional", "bold"]}
    assert len({tuple(h) for h in hooks.values()}) == 4      # every tone has its own hooks
    assert all(len(set(h)) == 3 for h in hooks.values())     # three different variants per tone
    ctas = {m: model_client.generate(Brief(**{**BRIEF, "optimize_for": m}))[0].cta.text
            for m in ["likes", "comments", "shares"]}
    assert len(set(ctas.values())) == 3


# ---- 5. scoring and ordering ------------------------------------------------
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


# ---- 6. scorer failures fall back to unscored variants ----------------------
@pytest.mark.parametrize("env", [
    {"STORAGE_MODE": "gcs", "GCS_BUCKET": ""},       # data_path() raises: no bucket
    {"CONFIG_PATH": "does/not/exist.yaml"},           # load_config() raises
])
def test_api_starts_unscored_when_the_scorer_cannot_be_located(env, monkeypatch):
    monkeypatch.setenv("MODEL_MODE", "mock")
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
