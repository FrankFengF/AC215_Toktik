"""
main.py - ScriptCue API (plan M2.13 app skeleton)

Purpose: HTTP API the frontend calls. Interactive docs (OpenAPI) at /docs.
           GET  /health        liveness + which generator / scorer is active
           GET  /v1/models     generator, variant count, scorer and code version of this deploy
           POST /v1/generate   Brief -> serving.n_candidates scripts, scored; the best
                               serving.n_variants returned, best first
                               (429 past serving.generate_per_ip_per_min per client IP;
                               422 if the brief, or every script written, hits the
                               content filter's api scope)
           POST /v1/score      one Script + optimize_for -> its engagement score (503 unscored)
         Every /v1/* request writes one JSON log line (request_log.py, docs/monitoring.md).
Inputs:  JSON Brief / ScoreRequest (shared.schemas); env MODEL_MODE (+ OLLAMA_URL /
         OLLAMA_MODEL for local, MODEL_SERVER_URL for remote), SCORER_VERSION, CORS_ORIGINS,
         GIT_COMMIT, GCP_PROJECT (log trace links), plus STORAGE_MODE / DATA_ROOT /
         CONFIG_PATH; config serving.n_candidates,
         serving.n_variants, serving.generate_per_ip_per_min
Outputs: JSON GenerateResponse / ScoreResponse / ModelsResponse (shared.schemas)
Run:     docker compose --profile app up api_service        (port 9000)
         or, from the repo root without Docker:
         uv run --project src/api_service uvicorn api_service.main:app --app-dir src --port 9000
"""

import os
import threading
import time
import traceback
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware

from api_service import model_client, request_log, scoring
from api_service.rate_limit import RateLimiter, client_ip
from shared.config import load_config
from shared.content_filter import ContentFilter
from shared.manifest import current_git_commit
from shared.schemas import (
    Brief,
    GenerateResponse,
    ModelsResponse,
    ScoreRequest,
    ScoreResponse,
    Script,
)


# ---- 1. startup: load the scorer and ready the generator, once ---------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.n_candidates = _serving_int("n_candidates", DEFAULT_N_CANDIDATES)
    app.state.n_variants = _serving_int("n_variants", DEFAULT_N_VARIANTS)
    app.state.generate_limit = RateLimiter(_serving_int("generate_per_ip_per_min",
                                                        DEFAULT_GENERATE_PER_MIN))
    app.state.git_commit = current_git_commit()  # GIT_COMMIT env in images, else `git`
    app.state.content_filter = _load_content_filter()
    app.state.scorer, app.state.scorer_version = scoring.load_scorer()
    if app.state.scorer is not None:
        # load torch + MiniLM now, not during the first user's request (scoring.warm_up)
        warmup_s = scoring.warm_up(app.state.scorer)
        request_log.emit("INFO" if warmup_s is not None else "ERROR", "scorer warm-up",
                         event="startup", scorer=app.state.scorer_version, warmup_s=warmup_s)
    # local / remote: check the backend and the model, and load it into memory.
    # remote runs this in the background: a model_server scaled to zero takes a while
    # to wake, and the API should come up (and pass Cloud Run's startup probe) first.
    if model_client.model_mode() == "remote":
        app.state.model_status = {"ready": False, "detail": "checking the model server"}
        threading.Thread(target=_prepare_in_background, args=(app,), daemon=True).start()
    else:
        app.state.model_status = model_client.prepare()
    yield


def _prepare_in_background(app: FastAPI):
    app.state.model_status = model_client.prepare()  # never raises


# Scripts generated per brief (model_server decodes this many at once) and how many of the
# best are returned. More candidates = more for the scorer to choose from (experiments.md §4B).
DEFAULT_N_CANDIDATES = 5
DEFAULT_N_VARIANTS = 3
DEFAULT_GENERATE_PER_MIN = 10


def _load_content_filter() -> ContentFilter:
    """config content_filter: policy with its stricter `api:` scope on top (profanity and
    suggestive words block here, unlike in the data pipeline); a missing config falls back
    to the defaults in shared/content_filter.py (the term lists ship with the code)."""
    try:
        cfg = load_config()
    except OSError:
        cfg = None
    return ContentFilter.from_config(cfg, scope="api")


def brief_blocked(cf: ContentFilter, brief: Brief) -> list[str]:
    """Blocking categories hit by any free-text field of the brief (empty = fine)."""
    found = set()
    for text in (brief.product, brief.product_details, brief.target_audience, brief.tone_custom):
        found.update(cf.blocked(text))
    return sorted(found)


def script_blocked(cf: ContentFilter, script: Script) -> list[str]:
    """Blocking categories hit by any text the model wrote: hook, every scene's shot,
    voiceover and on-screen text, the CTA and the hashtags (empty = fine to show)."""
    texts = [script.hook.text, script.cta.text, *script.hashtags]
    for scene in script.scenes:
        texts += [scene.shot, scene.voiceover, scene.on_screen_text]
    found = set()
    for text in texts:
        found.update(cf.blocked(text))
    return sorted(found)


def _serving_int(key: str, default: int) -> int:
    """One integer of config serving:. Like the scorer, a missing config must not stop the
    API from starting, so it falls back to the default."""
    try:
        return int(load_config()["serving"][key])
    except (OSError, KeyError, TypeError):
        return default


app = FastAPI(title="ScriptCue API", version="0.1.0", lifespan=lifespan)

# ---- 2. CORS: the browser calls this API from the frontend's origin ----------
origins = os.getenv("CORS_ORIGINS", "http://localhost:3000,http://localhost:5173")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in origins.split(",") if o.strip()],
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
    # lets the browser read how long a 429 asks it to wait, and the id to quote in a bug report
    expose_headers=["Retry-After", "X-Request-ID"],
)


# ---- 2b. monitoring: one structured log line per /v1/* request -----------------
# Endpoints add their own fields to request.state.log (model, candidates, json_failures, ...);
# this wraps every request, so 422 / 429 / 500 responses are logged as well.
EVENTS = {"/v1/generate": "generate", "/v1/score": "score", "/v1/models": "models"}


@app.middleware("http")
async def log_request(request: Request, call_next):
    event = EVENTS.get(request.url.path)
    if event is None or request.method == "OPTIONS":  # /health, /docs, CORS preflights
        return await call_next(request)
    request_id = uuid.uuid4().hex[:12]
    request.state.log = {}  # shared with the endpoint through the ASGI scope
    t0 = time.perf_counter()
    base = {"event": event, "request_id": request_id, "method": request.method,
            "path": request.url.path,
            **request_log.trace_field(request.headers.get("x-cloud-trace-context"))}
    try:
        response = await call_next(request)
    except Exception:  # a bug: log the traceback (Error Reporting picks it up), then 500
        request_log.emit("ERROR", traceback.format_exc(), **{
            **base, **request.state.log, "status": 500, "latency_ms": _ms_since(t0)})
        raise
    status = response.status_code
    request_log.emit(request_log.severity_for(status), f"{event} {status}", **{
        **base, **request.state.log, "status": status, "latency_ms": _ms_since(t0)})
    response.headers["X-Request-ID"] = request_id
    return response


def _ms_since(t0: float) -> int:
    return round((time.perf_counter() - t0) * 1000)


def _log_fields(request: Request) -> dict:
    """The dict this request's log line is built from (empty if the middleware skipped it)."""
    if not hasattr(request.state, "log"):
        request.state.log = {}
    return request.state.log


# ---- 3. endpoints -----------------------------------------------------------
@app.get("/health")
def health():
    """Liveness, plus whether the generator is ready and which scorer is loaded."""
    return {"status": "ok", "model": model_client.model_name(),
            "model_ready": app.state.model_status["ready"],
            "model_detail": app.state.model_status["detail"],  # what is missing, if not ready
            "scorer": app.state.scorer_version}


@app.get("/v1/models", response_model=ModelsResponse)
def models():
    """What this deployment serves: generator, variant count, scorer, code version."""
    scorer = app.state.scorer
    return ModelsResponse(
        model_mode=model_client.model_mode(),
        model=model_client.model_name(),
        model_ready=app.state.model_status["ready"],
        n_candidates=app.state.n_candidates,
        n_variants=app.state.n_variants,
        scorer=app.state.scorer_version,
        scorer_metrics=list(scorer.metric_names) if scorer is not None else [],
        git_commit=app.state.git_commit,
    )


@app.post("/v1/generate", response_model=GenerateResponse, responses={
    501: {"description": "MODEL_MODE is not a known generator"},
    502: {"description": "The model is unreachable or wrote no valid script"},
    429: {"description": "Too many generate calls from this IP; see the Retry-After header"},
    422: {"description": "Invalid brief, a brief the content filter refuses, or every "
                         "script written for it hit the filter"}})
def generate(brief: Brief, request: Request):  # body validated against Brief -> 422 if bad
    """Write serving.n_candidates scripts, return the best serving.n_variants, best first.

    501: unknown MODEL_MODE. 502: the model is unreachable or wrote no valid script.
    429: over serving.generate_per_ip_per_min. 422: the brief, or every script the model
    wrote, hits the content filter (scripts that hit are dropped before ranking). Without a
    scorer the variants come back unscored (`score` and `scorer` null)."""
    log = _log_fields(request)  # the brief's options only, never its free text
    log.update(model=model_client.model_name(), tone=brief.tone, length_s=brief.length_s,
               optimize_for=brief.optimize_for, candidates_requested=app.state.n_candidates)
    # Content filter, before the rate limit and any model work. The log records the
    # category only, never the words (same rule as the brief's free text above).
    cf = getattr(app.state, "content_filter", None) or _load_content_filter()
    blocked = brief_blocked(cf, brief)
    if blocked:
        log["content_blocked"] = blocked
        raise HTTPException(status_code=422, detail=(
            f"this brief cannot be used: it contains {', '.join(blocked)} content. "
            "Please rephrase it."))
    # Checked before any model work, and only for valid bodies (a 422 never gets here).
    peer = request.client.host if request.client else None
    wait_s = app.state.generate_limit.check(client_ip(request.headers, peer))
    if wait_s is not None:
        log["rate_limited"] = True
        raise HTTPException(status_code=429, headers={"Retry-After": str(wait_s)}, detail=(
            f"too many scripts requested from this address; try again in {wait_s} s"))
    t0 = time.perf_counter()
    stats = {}  # json_failures, output_tokens, tok_per_s (filled even when generate raises)
    try:
        scripts = model_client.generate(brief, n=app.state.n_candidates, stats=stats)
    except (model_client.ModelNotAvailable, model_client.ModelError) as e:
        log.update(stats, model_ms=_ms_since(t0), error=str(e)[:500])
        code = 501 if isinstance(e, model_client.ModelNotAvailable) else 502  # 502: unreachable / no valid output
        raise HTTPException(status_code=code, detail=str(e)) from e
    model_ms = _ms_since(t0)
    # Screen what the model wrote with the same filter: a brief that passed can still lead
    # a small model to swear or turn sexual. Scripts that hit are dropped before ranking;
    # the log records how many and the categories, never the words.
    kept, hit = [], set()
    for script in scripts:
        found = script_blocked(cf, script)
        hit.update(found)
        if not found:
            kept.append(script)
    log.update(candidates_blocked=len(scripts) - len(kept), blocked_categories=sorted(hit))
    if not kept:
        log.update(stats, model_ms=model_ms, candidates_valid=len(scripts))
        raise HTTPException(status_code=422, detail=(
            f"every script written for this brief contained {', '.join(sorted(hit))} content, "
            "so none can be shown. Try again, or rephrase the brief."))
    t_score = time.perf_counter()
    variants = scoring.build_variants(kept, brief, app.state.scorer, keep=app.state.n_variants)
    scored = variants[0].score is not None  # False without a model or if scoring failed
    log.update(stats, model_ms=model_ms, score_ms=_ms_since(t_score),
               candidates_valid=len(scripts), variants=len(variants), scored=scored,
               scorer=app.state.scorer_version if scored else None,
               # loaded but failed on this request: the API fell back to unscored variants
               scorer_failed=app.state.scorer is not None and not scored,
               top_score=variants[0].score.score if scored else None)
    return GenerateResponse(
        variants=variants,
        model=model_client.model_name(),
        scorer=app.state.scorer_version if scored else None,
        candidates=len(kept),
        latency_ms=round((time.perf_counter() - t0) * 1000),
    )


@app.post("/v1/score", response_model=ScoreResponse, responses={
    503: {"description": "No scorer is loaded, or it failed on this script"}})
def score(req: ScoreRequest, request: Request):
    """Score one script (e.g. a variant the user edited) the way /v1/generate scores variants.

    503 when no scorer is loaded or it fails: unlike /v1/generate there is nothing to
    return without a score."""
    t0 = time.perf_counter()
    log = _log_fields(request)
    log.update(optimize_for=req.optimize_for, scorer=app.state.scorer_version)
    if app.state.scorer is None:
        raise HTTPException(status_code=503, detail=(
            "no scorer model is loaded (scorer/<SCORER_VERSION>/model.joblib); "
            "see /health and the API log"))
    scores = scoring.score_variants([req.script], req.optimize_for, app.state.scorer)
    if scores is None:  # loaded but cannot predict (logged by score_variants)
        raise HTTPException(status_code=503, detail="the scorer failed on this script; see the API log")
    log["score"] = scores[0].score
    return ScoreResponse(
        score=scores[0],
        scorer=app.state.scorer_version,
        latency_ms=round((time.perf_counter() - t0) * 1000),
    )
