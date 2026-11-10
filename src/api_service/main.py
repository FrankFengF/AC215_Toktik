"""
main.py - ScriptCue API (plan M2.13 app skeleton)

Purpose: HTTP API the frontend calls. Interactive docs (OpenAPI) at /docs.
           GET  /health        liveness + which generator / scorer is active
           GET  /v1/models     generator, variant count, scorer and code version of this deploy
           POST /v1/generate   Brief -> serving.n_variants Script variants, scored and sorted
           POST /v1/score      one Script + optimize_for -> its engagement score (503 unscored)
Inputs:  JSON Brief / ScoreRequest (shared.schemas); env MODEL_MODE (+ OLLAMA_URL /
         OLLAMA_MODEL for local, MODEL_SERVER_URL for remote), SCORER_VERSION, CORS_ORIGINS,
         GIT_COMMIT, plus STORAGE_MODE / DATA_ROOT / CONFIG_PATH; config serving.n_variants
Outputs: JSON GenerateResponse / ScoreResponse / ModelsResponse (shared.schemas)
Run:     docker compose --profile app up api_service        (port 9000)
         or, from the repo root without Docker:
         uv run --project src/api_service uvicorn api_service.main:app --app-dir src --port 9000
"""

import os
import threading
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from api_service import model_client, scoring
from shared.config import load_config
from shared.manifest import current_git_commit
from shared.schemas import Brief, GenerateResponse, ModelsResponse, ScoreRequest, ScoreResponse


# ---- 1. startup: load the scorer and ready the generator, once ---------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.n_variants = _n_variants()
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


DEFAULT_N_VARIANTS = 3


def _n_variants() -> int:
    """Scripts per brief (serving.n_variants). The scorer re-ranks them, so more variants
    = more choice (experiments.md §4B); model_server decodes this many at once.
    Like the scorer, a missing config must not stop the API from starting."""
    try:
        return int(load_config()["serving"]["n_variants"])
    except (OSError, KeyError, TypeError):
        return DEFAULT_N_VARIANTS


app = FastAPI(title="ScriptCue API", version="0.1.0", lifespan=lifespan)

# ---- 2. CORS: the browser calls this API from the frontend's origin ----------
origins = os.getenv("CORS_ORIGINS", "http://localhost:3000,http://localhost:5173")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in origins.split(",") if o.strip()],
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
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
        n_variants=app.state.n_variants,
        scorer=app.state.scorer_version,
        scorer_metrics=list(scorer.metric_names) if scorer is not None else [],
        git_commit=app.state.git_commit,
    )


@app.post("/v1/generate", response_model=GenerateResponse, responses={
    501: {"description": "MODEL_MODE is not a known generator"},
    502: {"description": "The model is unreachable or wrote no valid script"}})
def generate(brief: Brief):  # FastAPI validates the body against Brief -> 422 if bad
    """Write serving.n_variants scripts for the brief; best engagement score first.

    501: unknown MODEL_MODE. 502: the model is unreachable or wrote no valid script.
    Without a scorer the variants come back unscored (`score` and `scorer` null)."""
    t0 = time.perf_counter()
    try:
        scripts = model_client.generate(brief, n=app.state.n_variants)
    except model_client.ModelNotAvailable as e:
        raise HTTPException(status_code=501, detail=str(e)) from e
    except model_client.ModelError as e:  # model unreachable or no valid output
        raise HTTPException(status_code=502, detail=str(e)) from e
    variants = scoring.build_variants(scripts, brief, app.state.scorer)
    scored = variants[0].score is not None  # False without a model or if scoring failed
    return GenerateResponse(
        variants=variants,
        model=model_client.model_name(),
        scorer=app.state.scorer_version if scored else None,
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
