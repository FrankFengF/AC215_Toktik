"""
main.py - ScriptCue API (plan M2.13 app skeleton)

Purpose: HTTP API the frontend calls.
           GET  /health        liveness + which generator / scorer is active
           POST /v1/generate   Brief -> 3 Script variants, scored and sorted
Inputs:  JSON Brief (shared.schemas.Brief); env MODEL_MODE (+ OLLAMA_URL / OLLAMA_MODEL
         for local), SCORER_VERSION, CORS_ORIGINS, plus STORAGE_MODE / DATA_ROOT / CONFIG_PATH
Outputs: JSON GenerateResponse (shared.schemas.GenerateResponse)
Run:     docker compose --profile app up api_service        (port 9000)
         or, from the repo root without Docker:
         uv run --project src/api_service uvicorn api_service.main:app --app-dir src --port 9000
"""

import os
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from api_service import model_client, scoring
from shared.schemas import Brief, GenerateResponse

N_VARIANTS = 3


# ---- 1. startup: load the scorer and ready the generator, once ---------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.scorer, app.state.scorer_version = scoring.load_scorer()
    # MODEL_MODE=local: checks Ollama and the model, and loads it into memory
    app.state.model_status = model_client.prepare()
    yield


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
    return {"status": "ok", "model": model_client.model_name(),
            "model_ready": app.state.model_status["ready"],
            "model_detail": app.state.model_status["detail"],  # what is missing, if not ready
            "scorer": app.state.scorer_version}


@app.post("/v1/generate", response_model=GenerateResponse)
def generate(brief: Brief):  # FastAPI validates the body against Brief -> 422 if bad
    t0 = time.perf_counter()
    try:
        scripts = model_client.generate(brief, n=N_VARIANTS)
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
