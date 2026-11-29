"""
test_request_log.py - the structured log line every /v1/* request writes (M3.9 monitoring).

Purpose: The log-based metrics and the dashboard (docs/monitoring.md) count fields of these
         lines, so the fields must be there with the right values: one line per request, the
         right severity, model statistics (valid candidates, JSON failures, decode speed),
         the rate limit and failures, a trace link on Cloud Run, and no free text of the brief.
Inputs:  config/pipeline.yaml (serving section); stdout captured by pytest; model calls faked
Outputs: pytest results
Run:     uv run pytest -q tests/unit/test_request_log.py
"""

import io
import json

import pytest
from fastapi.testclient import TestClient

from api_service import model_client, request_log
from api_service.main import app
from api_service.rate_limit import RateLimiter
from shared.config import load_config
from shared.schemas import Brief

SERVING = load_config()["serving"]
BRIEF = {"product": "Glow serum SECRET-NAME", "product_details": "Vitamin C serum. Under $25.",
         "target_audience": "college students", "tone": "playful", "length_s": 30,
         "optimize_for": "shares"}
VALID_JSON = model_client.generate(Brief(**BRIEF), n=1)[0].model_dump_json()


class FakeScorer:
    metric_names = ("likes", "comments", "shares")

    def score_script(self, script, weights):
        s = min(len(script.hook.text) / 100, 1.0)
        return {"score": s, "percentiles": {m: s for m in self.metric_names}}


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("STORAGE_MODE", "local")
    monkeypatch.setenv("DATA_ROOT", str(tmp_path))
    monkeypatch.setenv("MODEL_MODE", "mock")
    monkeypatch.delenv("GCP_PROJECT", raising=False)
    with TestClient(app, raise_server_exceptions=False) as c:
        yield c


def log_lines(capsys):
    """The JSON lines written since the last call (other output is ignored)."""
    out = capsys.readouterr().out
    return [json.loads(line) for line in out.splitlines() if line.startswith("{")]


def only(lines, event):
    found = [x for x in lines if x.get("event") == event]
    assert len(found) == 1, found
    return found[0]


# ---- 1. one line per request, with what the dashboard counts ----------------------
def test_generate_logs_one_line_with_model_and_scoring_fields(client, capsys):
    client.app.state.scorer, client.app.state.scorer_version = FakeScorer(), "v1-test"
    capsys.readouterr()
    r = client.post("/v1/generate", json=BRIEF)
    line = only(log_lines(capsys), "generate")

    assert line["severity"] == "INFO" and line["status"] == 200
    assert line["request_id"] == r.headers["X-Request-ID"]  # a user can quote it
    assert line["model"] == "mock" and line["path"] == "/v1/generate"
    assert line["candidates_requested"] == line["candidates_valid"] == SERVING["n_candidates"]
    assert line["variants"] == SERVING["n_variants"] and line["json_failures"] == 0
    assert line["scored"] is True and line["scorer"] == "v1-test" and line["scorer_failed"] is False
    assert line["top_score"] == r.json()["variants"][0]["score"]["score"]
    assert {"latency_ms", "model_ms", "score_ms"} <= set(line)
    assert (line["tone"], line["length_s"], line["optimize_for"]) == ("playful", 30, "shares")


def test_the_briefs_free_text_is_never_logged(client, capsys):
    capsys.readouterr()
    client.post("/v1/generate", json=BRIEF)
    out = capsys.readouterr().out
    assert "SECRET-NAME" not in out and "college students" not in out


def test_health_and_docs_are_not_logged(client, capsys):
    capsys.readouterr()
    client.get("/health")
    client.get("/openapi.json")
    assert log_lines(capsys) == []


# ---- 2. model statistics from the Ollama replies ------------------------------------
def ollama_reply(content, tokens=400, seconds=2.0):
    body = {"message": {"content": content}, "eval_count": tokens, "eval_duration": int(seconds * 1e9)}
    return io.BytesIO(json.dumps(body).encode())


def test_json_failures_tokens_and_speed_come_from_the_model_calls(client, capsys, monkeypatch):
    monkeypatch.setenv("MODEL_MODE", "local")
    first = iter([True])  # the very first call returns broken JSON, every other one is valid
    monkeypatch.setattr(model_client.urllib.request, "urlopen", lambda req, timeout: ollama_reply(
        "not json" if next(first, False) else VALID_JSON))
    capsys.readouterr()
    assert client.post("/v1/generate", json=BRIEF).status_code == 200
    line = only(log_lines(capsys), "generate")

    n = SERVING["n_candidates"]
    assert line["json_failures"] == 1                  # retried, then valid
    assert line["candidates_valid"] == n
    assert line["output_tokens"] == 400 * (n + 1)      # n valid calls + the failed one
    assert line["tok_per_s"] == 200.0                  # 400 tokens in 2 s per call


def test_no_valid_output_is_an_error_line_with_the_failures(client, capsys, monkeypatch):
    monkeypatch.setenv("MODEL_MODE", "local")
    monkeypatch.setattr(model_client.urllib.request, "urlopen",
                        lambda req, timeout: ollama_reply("{}"))
    capsys.readouterr()
    assert client.post("/v1/generate", json=BRIEF).status_code == 502
    line = only(log_lines(capsys), "generate")
    assert line["severity"] == "ERROR" and line["status"] == 502
    assert line["json_failures"] == SERVING["n_candidates"] * model_client.MAX_TRIES
    assert "no valid Script" in line["error"]


# ---- 3. the caller's mistakes and the rate limit are warnings ----------------------
def test_rate_limited_requests_are_warnings(client, capsys):
    client.app.state.generate_limit = RateLimiter(limit=1)
    client.post("/v1/generate", json=BRIEF)
    capsys.readouterr()
    assert client.post("/v1/generate", json=BRIEF).status_code == 429
    line = only(log_lines(capsys), "generate")
    assert line["severity"] == "WARNING" and line["rate_limited"] is True
    assert "model_ms" not in line  # refused before the model was called


def test_invalid_bodies_are_logged_as_warnings(client, capsys):
    capsys.readouterr()
    client.post("/v1/generate", json={**BRIEF, "length_s": 45})
    line = only(log_lines(capsys), "generate")
    assert (line["severity"], line["status"]) == ("WARNING", 422)


def test_score_without_a_scorer_is_logged(client, capsys):
    script = model_client.generate(Brief(**BRIEF), n=1)[0].model_dump()
    capsys.readouterr()
    client.post("/v1/score", json={"script": script})
    line = only(log_lines(capsys), "score")
    assert (line["severity"], line["status"], line["scorer"]) == ("ERROR", 503, None)


# ---- 4. a bug is logged with its traceback, and still answers 500 --------------------
def test_unhandled_exception_logs_the_traceback(client, capsys, monkeypatch):
    def boom(*args, **kwargs):
        raise RuntimeError("unexpected bug")
    monkeypatch.setattr(model_client, "generate", boom)
    capsys.readouterr()
    assert client.post("/v1/generate", json=BRIEF).status_code == 500
    line = only(log_lines(capsys), "generate")
    assert line["severity"] == "ERROR" and line["status"] == 500
    assert "Traceback" in line["message"] and "unexpected bug" in line["message"]


# ---- 5. on Cloud Run a line links to its request -----------------------------------
def test_trace_header_becomes_a_log_trace_link(client, capsys, monkeypatch):
    monkeypatch.setenv("GCP_PROJECT", "scriptcue-ac215")
    capsys.readouterr()
    client.get("/v1/models", headers={"X-Cloud-Trace-Context": "abc123def/456;o=1"})
    line = only(log_lines(capsys), "models")
    assert line["logging.googleapis.com/trace"] == "projects/scriptcue-ac215/traces/abc123def"


@pytest.mark.parametrize("status, severity", [(200, "INFO"), (422, "WARNING"), (429, "WARNING"),
                                              (502, "ERROR"), (503, "ERROR")])
def test_severity_follows_the_status(status, severity):
    assert request_log.severity_for(status) == severity


# ---- 6. startup: the scorer is warmed up before the first request ----------------------
class CountingScorer(FakeScorer):
    calls = 0

    def score_script(self, script, weights):
        CountingScorer.calls += 1
        return super().score_script(script, weights)


class BrokenScorer(FakeScorer):
    def score_script(self, script, weights):
        raise AttributeError("'TfidfVectorizer' object has no attribute '_tfidf'")


@pytest.mark.parametrize("scorer, severity, warmed", [(CountingScorer(), "INFO", True),
                                                      (BrokenScorer(), "ERROR", False)])
def test_startup_warms_the_scorer_and_logs_it(tmp_path, monkeypatch, capsys, scorer, severity, warmed):
    monkeypatch.setenv("MODEL_MODE", "mock")
    monkeypatch.setattr("api_service.scoring.load_scorer", lambda: (scorer, "v1-test"))
    CountingScorer.calls = 0
    capsys.readouterr()
    with TestClient(app) as c:  # startup must succeed either way
        assert c.get("/health").json()["scorer"] == "v1-test"
    line = only(log_lines(capsys), "startup")
    assert line["severity"] == severity and line["scorer"] == "v1-test"
    assert (line["warmup_s"] is not None) == warmed
    if warmed:
        assert CountingScorer.calls == 1  # one fixed script, before any request


def test_no_warm_up_without_a_scorer(client, capsys):
    # the client fixture starts with an empty DATA_ROOT: no scorer, so no startup line
    with TestClient(app):
        pass
    assert [x for x in log_lines(capsys) if x.get("event") == "startup"] == []


def test_generate_logs_blocked_candidates_by_category_never_the_words(client, capsys, monkeypatch):
    base = model_client.generate(Brief(**BRIEF))[0]
    bad = base.model_copy(deep=True)
    bad.scenes[0].voiceover = "Holy shit."
    monkeypatch.setattr(model_client, "generate", lambda brief, n=None, stats=None: [base, bad])
    capsys.readouterr()
    client.post("/v1/generate", json=BRIEF)
    line = only(log_lines(capsys), "generate")
    assert line["candidates_valid"] == 2 and line["candidates_blocked"] == 1
    assert line["blocked_categories"] == ["profanity"]
    assert "shit" not in json.dumps(line)
