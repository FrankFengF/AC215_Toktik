"""
System tests (M4.6): the running app, end to end, as a user and the frontend see it.

Scope: the containers started by `docker compose --profile app up` -- the nginx frontend
on :3000 and api_service on :9000 (MODEL_MODE=mock), with a scorer that the real
preprocess and scorer containers trained (tests/system/README.md). Part 1 drives the API
over HTTP; part 2 drives the web app in a headless Chromium (Playwright): fill in a brief,
generate, read the scored versions, switch, copy, find it in History, and the error state.
Nothing here is mocked inside the app; the only fake is the generator (mock mode) and,
in one test, a 502 the browser receives instead of the API's answer.

Skipped unless SCRIPTCUE_SYSTEM_API_URL is set (so `make test` stays offline). The browser
tests also need SCRIPTCUE_SYSTEM_WEB_URL and the `playwright` package with Chromium.
Run: make system-test   (builds, starts the app, runs this file, stops the app)
"""

import json
import os
import time
import urllib.error
import urllib.request

import pytest

API = os.getenv("SCRIPTCUE_SYSTEM_API_URL", "").rstrip("/")
WEB = os.getenv("SCRIPTCUE_SYSTEM_WEB_URL", "").rstrip("/")
SCORER = os.getenv("SCRIPTCUE_SYSTEM_SCORER", "")  # scorer version the API should have loaded

pytestmark = pytest.mark.skipif(not API, reason="SCRIPTCUE_SYSTEM_API_URL not set (no app)")

BRIEF = {
    "product": "Glow serum",
    "product_details": "Vitamin C serum for dull skin. Under $25.",
    "target_audience": "college students, 18-24",
    "tone": "playful",
    "length_s": 30,
    "optimize_for": "shares",
}


def call(method: str, path: str, body: dict | None = None, timeout: float = 120):
    """(status, headers, parsed JSON body) -- HTTP errors are returned, not raised."""
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(f"{API}{path}", data=data, method=method,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as res:
            return res.status, dict(res.headers), json.loads(res.read() or b"null")
    except urllib.error.HTTPError as e:
        return e.code, dict(e.headers), json.loads(e.read() or b"null")


# ---- 1. the API, over HTTP ---------------------------------------------------
def test_health_reports_the_mock_generator_and_the_trained_scorer():
    status, _, body = call("GET", "/health")
    assert status == 200
    assert body["status"] == "ok" and body["model"] == "mock" and body["model_ready"]
    if SCORER:
        assert body["scorer"] == SCORER


def test_generate_returns_three_scored_variants_best_first():
    status, _, body = call("POST", "/v1/generate", BRIEF)
    assert status == 200
    assert body["model"] == "mock" and body["candidates"] >= 3
    variants = body["variants"]
    assert sorted(v["id"] for v in variants) == ["A", "B", "C"]
    for v in variants:
        assert v["script"]["hook"]["text"] and v["script"]["scenes"] and v["script"]["cta"]["text"]
    if SCORER:
        assert body["scorer"] == SCORER
        scores = [v["score"]["score"] for v in variants]
        assert scores == sorted(scores, reverse=True)  # best first
        for v in variants:
            s = v["score"]
            assert 0 <= s["score"] <= 1
            assert set(s["percentiles"]) >= {"shares"}
            assert all(0 <= p <= 1 for p in s["percentiles"].values())
            assert s["weights"]["shares"] == max(s["weights"].values())  # ranked by shares


def test_score_endpoint_scores_one_script_like_generate_does():
    _, _, gen = call("POST", "/v1/generate", BRIEF)
    script = gen["variants"][0]["script"]
    status, _, body = call("POST", "/v1/score", {"script": script, "optimize_for": "shares"})
    if not SCORER:
        assert status == 503  # no scorer loaded
        return
    assert status == 200 and body["scorer"] == SCORER
    assert body["score"]["score"] == pytest.approx(gen["variants"][0]["score"]["score"], abs=1e-6)


@pytest.mark.parametrize("patch", [{"length_s": 45}, {"product": ""}, {"unknown_field": 1}])
def test_invalid_brief_is_422(patch):
    status, _, body = call("POST", "/v1/generate", {**BRIEF, **patch})
    assert status == 422 and "detail" in body


def test_content_filter_blocks_a_brief_with_422():
    status, _, body = call("POST", "/v1/generate", {**BRIEF, "product_details": "cheap c0caine"})
    assert status == 422
    assert "hard_drugs" in json.dumps(body["detail"])


def test_api_allows_the_web_origin():
    req = urllib.request.Request(f"{API}/health", headers={"Origin": "http://localhost:3000"})
    with urllib.request.urlopen(req, timeout=30) as res:
        assert res.headers["access-control-allow-origin"] == "http://localhost:3000"


# ---- 2. the web app, in a browser -------------------------------------------
@pytest.fixture(scope="module")
def browser():
    if not WEB:
        pytest.skip("SCRIPTCUE_SYSTEM_WEB_URL not set")
    sync_api = pytest.importorskip("playwright.sync_api")
    with sync_api.sync_playwright() as p:
        b = p.chromium.launch()
        yield b
        b.close()


@pytest.fixture
def page(browser):
    context = browser.new_context(viewport={"width": 1440, "height": 900},
                                  permissions=["clipboard-read", "clipboard-write"])
    page = context.new_page()
    page.goto(WEB)
    yield page
    context.close()


PRODUCT = "CI test serum"  # not one of the seeded History samples


def fill_brief(page, product: str = PRODUCT, audience: str = "college students"):
    for label, text in (("Product", product), ("Audience", audience)):
        page.get_by_role("textbox", name=label).click()
        page.keyboard.type(text)
    page.get_by_label("Anything it must say? Optional").fill("Under $25.")


def test_user_generates_a_script_switches_versions_and_copies_it(page):
    generate = page.get_by_role("button", name="Generate script")
    assert generate.is_disabled()  # no product yet
    fill_brief(page)
    generate.click()

    copy = page.get_by_role("button", name="Copy script")
    copy.wait_for(timeout=90_000)  # the API call, then the cover animation
    versions = page.get_by_role("list", name="Versions").get_by_role("button")
    assert versions.count() == 3
    if SCORER:  # each version shows a 0-100 score, not "unscored"
        for i in range(3):
            assert versions.nth(i).inner_text().split()[-1].isdigit()
        footer = page.get_by_test_id("score-footer")
        assert "Shares" in footer.inner_text() and "ranked by shares" in footer.inner_text()

    # the best version is open; pick another one
    selected = versions.and_(page.locator("[aria-pressed=true]")).inner_text().split()[1]
    other = next(v for v in "ABC" if v != selected)
    page.get_by_role("button", name=f"Version {other}").click()
    page.get_by_role("heading", name=f"Version {other}").wait_for()

    copy.click()
    copied = page.evaluate("navigator.clipboard.readText()")
    assert len(copied) > 50

    page.get_by_text("History", exact=True).first.click()
    page.get_by_text(PRODUCT).first.wait_for()


def test_user_sees_an_error_when_the_api_fails(page):
    page.route("**/v1/generate", lambda route: route.fulfill(
        status=502, content_type="application/json",
        body=json.dumps({"detail": "model server unreachable"})))
    fill_brief(page)
    page.get_by_role("button", name="Generate script").click()
    page.get_by_role("alert").wait_for(timeout=30_000)
    assert page.get_by_role("alert").is_visible()


# ---- 3. last: uses up this client's rate limit -------------------------------
def test_rate_limit_answers_429_with_retry_after():
    for _ in range(15):
        status, headers, _ = call("POST", "/v1/generate", BRIEF)
        if status == 429:
            retry = {k.lower(): v for k, v in headers.items()}["retry-after"]
            assert int(retry) > 0
            return
        assert status == 200
        time.sleep(0.1)
    pytest.fail("no 429 after 15 generate calls")
