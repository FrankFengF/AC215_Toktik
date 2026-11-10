"""
main.py - ScriptCue API (plan M2.13 app skeleton)

Purpose: HTTP API the frontend calls. Interactive docs (OpenAPI) at /docs.
           GET  /health        liveness + which generator / scorer is active
           GET  /v1/models     generator, variant count, scorer and code version of this deploy
           POST /v1/generate   Brief -> serving.n_candidates scripts, scored; the best
                               serving.n_variants returned, best first
                               (429 past serving.generate_per_ip_per_min per client IP)
           POST /v1/score      one Script + optimize_for -> its engagement score (503 unscored)
Inputs:  JSON Brief / ScoreRequest (shared.schemas); env MODEL_MODE (+ OLLAMA_URL /
         OLLAMA_MODEL for local, MODEL_SERVER_URL for remote), SCORER_VERSION, CORS_ORIGINS,
         GIT_COMMIT, plus STORAGE_MODE / DATA_ROOT / CONFIG_PATH; config serving.n_candidates,
         serving.n_variants, serving.generate_per_ip_per_min
Outputs: JSON GenerateResponse / ScoreResponse / ModelsResponse (shared.schemas)
Run:     docker compose --profile app up api_service        (port 9000)
         or, from the repo root without Docker:
         uv run --project src/api_service uvicorn api_service.main:app --app-dir src --port 9000
"""

import os
import threading
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware

from api_service import model_client, scoring
from api_service.rate_limit import RateLimiter, client_ip
from shared.config import load_config
from shared.manifest import current_git_commit
from shared.schemas import Brief, GenerateResponse, ModelsResponse, ScoreRequest, ScoreResponse


# ---- 1. startup: load the scorer and ready the generator, once ---------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.n_candidates = _serving_int("n_candidates", DEFAULT_N_CANDIDATES)
    app.state.n_variants = _serving_int("n_variants", DEFAULT_N_VARIANTS)
    app.state.generate_limit = RateLimiter(_serving_int("generate_per_ip_per_min",
                                                        DEFAULT_GENERATE_PER_MIN))
    app.state.git_commit = current_git_commit()  # GIT_COMMIT env in images, else `git`
    app.state.scorer, app.state.scorer_version = scoring.load_scorer()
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
    expose_headers=["Retry-After"],  # lets the browser read how long a 429 asks it to wait
)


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
    429: {"description": "Too many generate calls from this IP; see the Retry-After header"}})
def generate(brief: Brief, request: Request):  # body validated against Brief -> 422 if bad
    """Write serving.n_candidates scripts, return the best serving.n_variants, best first.

    501: unknown MODEL_MODE. 502: the model is unreachable or wrote no valid script.
    429: over serving.generate_per_ip_per_min. Without a scorer the variants come back
    unscored (`score` and `scorer` null)."""
    # Checked before any model work, and only for valid bodies (a 422 never gets here).
    peer = request.client.host if request.client else None
    wait_s = app.state.generate_limit.check(client_ip(request.headers, peer))
    if wait_s is not None:
        raise HTTPException(status_code=429, headers={"Retry-After": str(wait_s)}, detail=(
            f"too many scripts requested from this address; try again in {wait_s} s"))
    t0 = time.perf_counter()
    try:
        scripts = model_client.generate(brief, n=app.state.n_candidates)
    except model_client.ModelNotAvailable as e:
        raise HTTPException(status_code=501, detail=str(e)) from e
    except model_client.ModelError as e:  # model unreachable or no valid output
        raise HTTPException(status_code=502, detail=str(e)) from e
    variants = scoring.build_variants(scripts, brief, app.state.scorer, keep=app.state.n_variants)
    scored = variants[0].score is not None  # False without a model or if scoring failed
    return GenerateResponse(
        variants=variants,
        model=model_client.model_name(),
        scorer=app.state.scorer_version if scored else None,
        candidates=len(scripts),
        latency_ms=round((time.perf_counter() - t0) * 1000),
    )


@app.post("/v1/score", response_model=ScoreResponse, responses={
    503: {"description": "No scorer is loaded, or it failed on this script"}})
def score(req: ScoreRequest):
    """Score one script (e.g. a variant the user edited) the way /v1/generate scores variants.

    503 when no scorer is loaded or it fails: unlike /v1/generate there is nothing to
    return without a score."""
    t0 = time.perf_counter()
    if app.state.scorer is None:
        raise HTTPException(status_code=503, detail=(
            "no scorer model is loaded (scorer/<SCORER_VERSION>/model.joblib); "
            "see /health and the API log"))
    scores = scoring.score_variants([req.script], req.optimize_for, app.state.scorer)
    if scores is None:  # loaded but cannot predict (logged by score_variants)
        raise HTTPException(status_code=503, detail="the scorer failed on this script; see the API log")
    return ScoreResponse(
        score=scores[0],
        scorer=app.state.scorer_version,
        latency_ms=round((time.perf_counter() - t0) * 1000),
    )
