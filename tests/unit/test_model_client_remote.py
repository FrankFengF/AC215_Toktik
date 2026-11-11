"""
test_model_client_remote.py - MODEL_MODE=remote (model_server on Cloud Run), no network.

Purpose: The remote backend sends the same Ollama request as local plus what Cloud Run
         needs: the model tag from config, a thread count, and a Google ID token. These
         tests fake urlopen / the token fetch and check exactly what goes over the wire,
         the error messages a broken deploy produces, and the token cache.
Inputs:  config/pipeline.yaml (serving section), monkeypatched urllib / google-auth
Outputs: pytest results
Run:     uv run pytest -q tests/unit/test_model_client_remote.py
"""

import io
import json
import urllib.error

import pytest
from fastapi.testclient import TestClient

from api_service import model_client
from api_service.main import app
from shared.config import load_config
from shared.schemas import Brief

SERVING = load_config()["serving"]
URL = "https://scriptcue-model-123.us-central1.run.app"
BRIEF = Brief(product="Glow serum", product_details="Vitamin C serum. Under $25.",
              target_audience="college students", tone="playful", length_s=30,
              optimize_for="shares")
VALID_JSON = model_client._mock_script(BRIEF, 0).model_dump_json()


@pytest.fixture(autouse=True)
def remote(monkeypatch):
    monkeypatch.setenv("MODEL_MODE", "remote")
    monkeypatch.setenv("MODEL_SERVER_URL", URL)
    model_client._tokens.clear()  # no token cached from another test
    yield
    model_client._tokens.clear()


def fake_urlopen(sent, reply):
    """urlopen stand-in: records each Request, answers every call with `reply` (a dict)."""
    def _fake(req, timeout):
        body = json.loads(req.data) if req.data else None
        sent.append({"url": req.full_url, "headers": dict(req.header_items()),
                     "body": body, "timeout": timeout})
        return io.BytesIO(json.dumps(reply).encode())  # supports `with` and .read()
    return _fake


# ---- 1. what a remote request looks like ---------------------------------------
def test_remote_chat_request_carries_token_and_model(monkeypatch):
    sent = []
    monkeypatch.setattr(model_client, "_id_token", lambda audience: f"token-for:{audience}")
    monkeypatch.setattr(model_client.urllib.request, "urlopen",
                        fake_urlopen(sent, {"message": {"content": VALID_JSON}}))

    scripts = model_client.generate(BRIEF, n=1)

    assert len(scripts) == 1
    req = sent[0]
    assert req["url"] == f"{URL}/api/chat"
    # the token's audience must be the service URL, or Cloud Run rejects it
    assert req["headers"]["Authorization"] == f"Bearer token-for:{URL}"
    assert req["body"]["model"] == SERVING["model"]  # same config the image was built from
    assert req["body"]["think"] is False
    assert "keep_alive" not in req["body"]  # the server keeps the model loaded (-1)
    assert req["timeout"] == SERVING["request_timeout_s"]


@pytest.mark.parametrize("threads, sent", [(4, 4), (None, None)])  # CPU serving / GPU serving
def test_num_thread_is_sent_only_when_configured(monkeypatch, threads, sent):
    monkeypatch.setattr(model_client, "_serving", lambda: {**SERVING, "num_thread": threads})
    monkeypatch.setattr(model_client, "_id_token", lambda audience: "t")
    reqs = []
    monkeypatch.setattr(model_client.urllib.request, "urlopen",
                        fake_urlopen(reqs, {"message": {"content": VALID_JSON}}))
    model_client.generate(BRIEF, n=1)
    assert reqs[0]["body"]["options"].get("num_thread") == sent


def test_local_request_is_unchanged_by_remote_settings(monkeypatch):
    monkeypatch.setenv("MODEL_MODE", "local")
    sent = []
    monkeypatch.setattr(model_client.urllib.request, "urlopen",
                        fake_urlopen(sent, {"message": {"content": VALID_JSON}}))
    model_client.generate(BRIEF, n=1)
    req = sent[0]
    assert req["url"].startswith(model_client.ollama_url())
    assert "Authorization" not in req["headers"]
    assert "num_thread" not in req["body"]["options"]
    assert req["body"]["keep_alive"] == model_client.KEEP_ALIVE
    assert req["body"]["think"] is False


def test_plain_http_url_is_a_local_proxy_and_gets_no_token(monkeypatch):
    # `gcloud run services proxy scriptcue-model --port 8081` adds the token itself
    monkeypatch.setenv("MODEL_SERVER_URL", "http://localhost:8081")
    monkeypatch.setattr(model_client, "_id_token", lambda audience: pytest.fail("no token wanted"))
    sent = []
    monkeypatch.setattr(model_client.urllib.request, "urlopen",
                        fake_urlopen(sent, {"message": {"content": VALID_JSON}}))
    model_client.generate(BRIEF, n=1)
    assert "Authorization" not in sent[0]["headers"]


# ---- 2. a broken deploy says what to fix --------------------------------------
def test_remote_without_url_is_a_clear_error(monkeypatch):
    monkeypatch.setenv("MODEL_SERVER_URL", "")
    with pytest.raises(model_client.ModelError, match="MODEL_SERVER_URL is not set"):
        model_client.generate(BRIEF, n=1)


def test_forbidden_call_points_at_the_invoker_role(monkeypatch):
    monkeypatch.setattr(model_client, "_id_token", lambda audience: "t")

    def refuse(req, timeout):
        raise urllib.error.HTTPError(req.full_url, 403, "Forbidden", {}, io.BytesIO(b"denied"))
    monkeypatch.setattr(model_client.urllib.request, "urlopen", refuse)

    with pytest.raises(model_client.ModelError, match="roles/run.invoker"):
        model_client.generate(BRIEF, n=1)


def test_token_failure_suggests_the_local_proxy(monkeypatch):
    import google.auth.exceptions
    import google.oauth2.id_token

    def no_credentials(request, audience):
        raise google.auth.exceptions.DefaultCredentialsError("no metadata server")
    monkeypatch.setattr(google.oauth2.id_token, "fetch_id_token", no_credentials)

    with pytest.raises(model_client.ModelError, match="gcloud run services proxy"):
        model_client._id_token(URL)


def http_error(code, body=b"aborted"):
    return lambda req: urllib.error.HTTPError(req.full_url, code, "err", {}, io.BytesIO(body))


def flaky_urlopen(errors, reply, calls):
    """Raise each error factory in `errors` once, in order, then answer with `reply`."""
    pending = list(errors)

    def _fake(req, timeout):
        calls.append(req.full_url)
        if pending:
            raise pending.pop(0)(req)
        return io.BytesIO(json.dumps(reply).encode())
    return _fake


def test_cloud_run_abort_is_retried_with_backoff(monkeypatch):
    # "The request was aborted because there was no available instance" (Cloud Run, 500)
    monkeypatch.setattr(model_client, "_id_token", lambda audience: "t")
    waited, calls = [], []
    monkeypatch.setattr(model_client.time, "sleep", waited.append)
    monkeypatch.setattr(model_client.urllib.request, "urlopen", flaky_urlopen(
        [http_error(500), http_error(429)], {"message": {"content": VALID_JSON}}, calls))

    assert len(model_client.generate(BRIEF, n=1)) == 1
    assert len(calls) == 3
    assert waited == list(model_client.RETRY_WAITS_S)  # 2 s, then 6 s


def test_retries_give_up_and_report_the_error(monkeypatch):
    monkeypatch.setattr(model_client, "_id_token", lambda audience: "t")
    monkeypatch.setattr(model_client.time, "sleep", lambda s: None)
    calls = []
    monkeypatch.setattr(model_client.urllib.request, "urlopen",
                        flaky_urlopen([http_error(503)] * 5, {}, calls))
    with pytest.raises(model_client.ModelError, match="Ollama error 503") as err:
        model_client._ollama("/api/tags")
    assert len(calls) == 1 + len(model_client.RETRY_WAITS_S)
    # Cloud Run's "Rate exceeded" means the instances are full, not that the image is wrong
    assert "max_instances" in str(err.value) and "make deploy-model" not in str(err.value)


def test_client_errors_and_local_mode_are_not_retried(monkeypatch):
    monkeypatch.setattr(model_client.time, "sleep", lambda s: pytest.fail("should not wait"))
    calls = []
    monkeypatch.setattr(model_client, "_id_token", lambda audience: "t")
    monkeypatch.setattr(model_client.urllib.request, "urlopen",
                        flaky_urlopen([http_error(404)], {}, calls))
    with pytest.raises(model_client.ModelError):  # 404: retrying cannot help
        model_client._ollama("/api/tags")

    monkeypatch.setenv("MODEL_MODE", "local")  # Ollama on this machine: no Cloud Run in between
    monkeypatch.setattr(model_client.urllib.request, "urlopen",
                        flaky_urlopen([http_error(500)], {}, calls))
    with pytest.raises(model_client.ModelError):
        model_client._ollama("/api/tags")
    assert len(calls) == 2


# ---- 3. the token is fetched once, reused, and renewed before it expires ---------
def test_id_token_is_cached_per_audience_and_refreshed_after_ttl(monkeypatch):
    import google.oauth2.id_token
    fetched = []
    monkeypatch.setattr(google.oauth2.id_token, "fetch_id_token",
                        lambda request, audience: fetched.append(audience) or f"tok{len(fetched)}")
    now = [1000.0]
    monkeypatch.setattr(model_client.time, "monotonic", lambda: now[0])

    assert model_client._id_token(URL) == "tok1"
    assert model_client._id_token(URL) == "tok1"            # cached
    now[0] += model_client.TOKEN_TTL_S + 1                  # 45 min later
    assert model_client._id_token(URL) == "tok2"            # renewed
    assert fetched == [URL, URL]


# ---- 4. startup: prepare() checks the image's model and loads it ----------------
def fake_ollama_api(listed, calls):
    def _fake(path, body=None):
        calls.append(path)
        return {"models": [{"name": n} for n in listed]} if path == "/api/tags" else {}
    return _fake


def test_prepare_remote_loads_the_configured_model(monkeypatch):
    calls = []
    monkeypatch.setattr(model_client, "_ollama", fake_ollama_api([SERVING["model"]], calls))
    assert model_client.prepare() == {"ready": True, "detail": None}
    assert calls == ["/api/tags", "/api/generate"]


def test_prepare_remote_reports_an_image_with_another_model(monkeypatch):
    calls = []
    monkeypatch.setattr(model_client, "_ollama", fake_ollama_api(["qwen2.5:1.5b"], calls))
    status = model_client.prepare()
    assert status["ready"] is False and "make deploy-model" in status["detail"]


def test_api_in_remote_mode_starts_without_waiting_for_the_model_server(tmp_path, monkeypatch):
    monkeypatch.setenv("STORAGE_MODE", "local")
    monkeypatch.setenv("DATA_ROOT", str(tmp_path))
    monkeypatch.setattr(model_client, "prepare", lambda: {"ready": True, "detail": None})
    with TestClient(app) as c:
        body = c.get("/health").json()
    assert body["model"] == SERVING["model"]
