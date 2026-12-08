"""
test_rate_limit.py - the per-IP cap on POST /v1/generate (api_service/rate_limit.py).

Purpose: The public API must refuse a client past serving.generate_per_ip_per_min with a 429
         and a Retry-After, count only that client, forget calls older than a minute, not be
         escapable by forging X-Forwarded-For, and leave cheap endpoints alone.
Inputs:  config/pipeline.yaml (serving section); time.monotonic is faked, nothing sleeps
Outputs: pytest results
Run:     uv run pytest -q tests/unit/test_rate_limit.py
"""

import pytest
from fastapi.testclient import TestClient

from api_service import model_client, rate_limit
from api_service.main import app
from api_service.rate_limit import RateLimiter, client_ip
from shared.config import load_config
from shared.schemas import Brief

BRIEF = {"product": "Glow serum", "product_details": "Vitamin C serum. Under $25.",
         "target_audience": "college students", "tone": "playful", "length_s": 30,
         "optimize_for": "shares"}


@pytest.fixture
def clock(monkeypatch):
    """A fake time.monotonic for rate_limit; advance it with clock[0] += seconds."""
    now = [1000.0]
    monkeypatch.setattr(rate_limit.time, "monotonic", lambda: now[0])
    return now


# ---- 1. RateLimiter ---------------------------------------------------------------
def test_allows_the_limit_then_says_how_long_to_wait(clock):
    limiter = RateLimiter(limit=3)
    assert [limiter.check("a") for _ in range(3)] == [None, None, None]
    clock[0] += 20
    assert limiter.check("a") == 40  # the first call leaves the 60 s window in 40 s


def test_clients_are_counted_separately(clock):
    limiter = RateLimiter(limit=1)
    assert limiter.check("a") is None
    assert limiter.check("a") is not None
    assert limiter.check("b") is None


def test_calls_older_than_the_window_stop_counting(clock):
    limiter = RateLimiter(limit=2)
    limiter.check("a")
    clock[0] += 30
    limiter.check("a")
    assert limiter.check("a") is not None   # 2 calls in the last 60 s
    clock[0] += 31                          # the first one is now 61 s old
    assert limiter.check("a") is None
    assert limiter.check("a") is not None   # refused calls were not recorded as calls


def test_limit_zero_switches_limiting_off(clock):
    limiter = RateLimiter(limit=0)
    assert all(limiter.check("a") is None for _ in range(100))


def test_idle_clients_are_forgotten_when_too_many_are_tracked(clock, monkeypatch):
    monkeypatch.setattr(rate_limit, "MAX_TRACKED_CLIENTS", 3)
    limiter = RateLimiter(limit=1)
    for c in ["a", "b", "c"]:
        limiter.check(c)
    clock[0] += 61                          # a, b, c are idle now
    limiter.check("d")                      # 4 tracked > 3 -> the idle ones are dropped
    assert set(limiter._calls) == {"d"}


# ---- 2. which IP is the client ------------------------------------------------------
@pytest.mark.parametrize("headers, peer, expected", [
    ({}, "127.0.0.1", "127.0.0.1"),                                   # local, no proxy
    ({"x-forwarded-for": "203.0.113.7"}, "169.254.1.1", "203.0.113.7"),  # Cloud Run
    ({"x-forwarded-for": "1.2.3.4, 203.0.113.7"}, "169.254.1.1", "203.0.113.7"),  # forged prefix
    ({"x-forwarded-for": "  "}, None, "unknown"),
])
def test_client_ip_is_the_last_forwarded_entry_else_the_peer(headers, peer, expected, monkeypatch):
    monkeypatch.delenv("PROXY_ENTRIES_AFTER_CLIENT", raising=False)  # Cloud Run: the default
    assert client_ip(headers, peer) == expected


# Behind the GKE Ingress the load balancer appends "client, load balancer": the client is the
# second-to-last entry, and a forged prefix still does not change it.
@pytest.mark.parametrize("xff, expected", [
    ("203.0.113.7, 34.36.1.2", "203.0.113.7"),
    ("1.2.3.4, 203.0.113.7, 34.36.1.2", "203.0.113.7"),   # forged prefix
    ("34.36.1.2", "34.36.1.2"),                           # fewer entries: the oldest one
])
def test_client_ip_behind_the_gke_ingress(xff, expected, monkeypatch):
    monkeypatch.setenv("PROXY_ENTRIES_AFTER_CLIENT", "1")
    assert client_ip({"x-forwarded-for": xff}, "10.0.0.5") == expected
    assert client_ip({"x-forwarded-for": xff}, "10.0.0.5", entries_after_client=1) == expected


# ---- 3. through the API ---------------------------------------------------------------
@pytest.fixture
def client(tmp_path, monkeypatch, clock):
    monkeypatch.setenv("STORAGE_MODE", "local")
    monkeypatch.setenv("DATA_ROOT", str(tmp_path))
    monkeypatch.setenv("MODEL_MODE", "mock")
    with TestClient(app) as c:
        c.app.state.generate_limit = RateLimiter(limit=2)  # small, so the test is short
        yield c


def from_ip(ip, forged=None):
    xff = f"{forged}, {ip}" if forged else ip
    return {"X-Forwarded-For": xff}


def test_the_limit_comes_from_config(tmp_path, monkeypatch):
    monkeypatch.setenv("STORAGE_MODE", "local")
    monkeypatch.setenv("DATA_ROOT", str(tmp_path))
    monkeypatch.setenv("MODEL_MODE", "mock")
    with TestClient(app) as c:
        assert c.app.state.generate_limit.limit == load_config()["serving"]["generate_per_ip_per_min"]


def test_generate_past_the_limit_is_429_with_retry_after(client):
    for _ in range(2):
        assert client.post("/v1/generate", json=BRIEF, headers=from_ip("203.0.113.7")).status_code == 200
    r = client.post("/v1/generate", json=BRIEF, headers=from_ip("203.0.113.7"))
    assert r.status_code == 429
    assert r.headers["Retry-After"] == "60"
    assert "try again in 60 s" in r.json()["detail"]  # what the frontend shows


def test_another_ip_is_not_affected(client):
    for _ in range(3):
        client.post("/v1/generate", json=BRIEF, headers=from_ip("203.0.113.7"))
    assert client.post("/v1/generate", json=BRIEF, headers=from_ip("198.51.100.9")).status_code == 200


def test_forging_x_forwarded_for_does_not_escape_the_limit(client):
    for fake in ["1.1.1.1", "2.2.2.2"]:
        client.post("/v1/generate", json=BRIEF, headers=from_ip("203.0.113.7", forged=fake))
    r = client.post("/v1/generate", json=BRIEF, headers=from_ip("203.0.113.7", forged="3.3.3.3"))
    assert r.status_code == 429


def test_invalid_bodies_do_not_use_up_the_limit(client):
    for _ in range(5):
        assert client.post("/v1/generate", json={**BRIEF, "length_s": 45}).status_code == 422
    assert client.post("/v1/generate", json=BRIEF).status_code == 200


def test_the_limit_is_checked_before_the_model_is_called(client, monkeypatch):
    calls = []
    real = model_client.generate
    monkeypatch.setattr(model_client, "generate", lambda brief, n, **kw: calls.append(n) or real(brief, n))
    for _ in range(4):
        client.post("/v1/generate", json=BRIEF)
    assert len(calls) == 2  # the two refused requests never reached the generator


def test_cheap_endpoints_are_not_limited(client):
    script = model_client.generate(Brief(**BRIEF), n=1)[0].model_dump()
    for _ in range(5):
        assert client.get("/health").status_code == 200
        assert client.get("/v1/models").status_code == 200
        assert client.post("/v1/score", json={"script": script}).status_code == 503  # no scorer, not 429
