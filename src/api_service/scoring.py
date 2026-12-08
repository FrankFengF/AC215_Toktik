"""
scoring.py - attach engagement scores to generated variants (plan M2.13)

Purpose: load the M2.9 scorer once if its model file exists, then score each
         variant with weights taken from Brief.optimize_for. Without a usable model,
         or when scoring a request fails, the API still works and returns unscored
         variants (score = None), so `make app` runs on a fresh clone with no data.
Inputs:  scorer/<SCORER_VERSION>/model.joblib via shared.io_utils
         (SCORER_VERSION defaults to DATA_VERSION, i.e. v1)
Outputs: list[shared.schemas.Variant], best score first, with captions copied from the
         voiceover into empty on_screen_text after scoring
Run:     not a script; used by api_service/main.py
"""

import logging
import os
import string
import time

from scorer.score import MODEL_FILE, EngagementScorer, weights_for_metric
from shared.config import data_version, load_config
from shared.io_utils import data_path, exists
from shared.schemas import Brief, Scene, Script, TimedText, Variant, VariantScore

log = logging.getLogger(__name__)


def scorer_version():
    return os.getenv("SCORER_VERSION", "").strip() or data_version(load_config())


def load_scorer(sleep=time.sleep):
    """Return (scorer, version), or (None, None) when no usable model can be loaded.

    SCORER_LOAD_ATTEMPTS (default 1) retries a load that raised, SCORER_LOAD_RETRY_S apart.
    On GKE a new pod can start before Workload Identity hands it credentials (the bucket
    answers 401 for the first seconds), and the scorer is loaded only once, so the GKE overlay
    sets a few attempts. A missing model file is not retried: it will not appear by waiting.
    """
    attempts = max(1, int(os.getenv("SCORER_LOAD_ATTEMPTS", "1") or 1))
    delay_s = float(os.getenv("SCORER_LOAD_RETRY_S", "5") or 5)
    path = None
    for attempt in range(1, attempts + 1):
        try:
            version = scorer_version()
            path = f"{data_path('scorer', version)}/{MODEL_FILE}"
            if not exists(path):
                log.warning("no scorer model at %s -- variants will be unscored", path)
                return None, None
            return EngagementScorer.load(path), version
        # Nothing here may take the API down: a missing config, storage it cannot reach
        # (e.g. STORAGE_MODE=gcs without a bucket or credentials), a corrupt pickle.
        except Exception:
            if attempt < attempts:
                log.warning("could not load scorer from %s (attempt %d of %d), retrying in %.0f s",
                            path or "(path not resolved)", attempt, attempts, delay_s,
                            exc_info=True)
                sleep(delay_s)
                continue
            log.exception("could not load scorer from %s -- variants will be unscored",
                          path or "(path not resolved)")
    return None, None


def warm_up(scorer) -> float | None:
    """Score one fixed script at startup; returns the seconds it took, or None if it failed.

    The scorer loads torch and the MiniLM encoder on its first call: 15 s on a warm disk and
    55 s in a fresh container (measured 2026-11-10), which the first user after every cold
    start would otherwise wait for. At startup the load gets Cloud Run's startup CPU boost,
    and request latencies only measure requests. Never raises: a failure here shows up as
    unscored variants later, exactly as it would without the warm-up.
    """
    script = Script(hook=TimedText(text="Warm-up hook", start_s=0, end_s=2),
                    scenes=[Scene(id=1, start_s=2, end_s=10, voiceover="Warm-up line")],
                    cta=TimedText(text="Warm-up call to action", start_s=10, end_s=12),
                    estimated_duration_s=12)
    t0 = time.perf_counter()
    if score_variants([script], "shares", scorer) is None:  # logged there
        return None
    return round(time.perf_counter() - t0, 1)


def add_captions(script: Script) -> Script:
    """Copy each scene's voiceover into an empty on_screen_text (captions).

    Prompt v2 tells the model to leave on_screen_text empty (shared/prompt_template.py), so
    the app adds captions itself, after scoring. Captions the model did write are kept.
    """
    scenes = [s if s.on_screen_text or not s.voiceover
              else s.model_copy(update={"on_screen_text": s.voiceover})
              for s in script.scenes]
    return script.model_copy(update={"scenes": scenes})


def without_auto_captions(script: Script) -> Script:
    """Undo add_captions before scoring: drop captions that only repeat the voiceover.

    /v1/generate scores scripts before captions are added. A user who sends a returned
    variant to /v1/score then gets the same score, because the copied captions are ignored.
    """
    scenes = [s.model_copy(update={"on_screen_text": ""}) if s.on_screen_text == s.voiceover
              else s for s in script.scenes]
    return script.model_copy(update={"scenes": scenes})


def score_variants(scripts: list[Script], optimize_for: str, scorer) -> list[VariantScore] | None:
    """One VariantScore per script, weighted towards `optimize_for`, or None if scoring fails.

    A model can load and still fail to predict (e.g. a pickle from another
    scikit-learn version), or predict different metrics than schemas.Metric
    (weights_for_metric raises). Either way the variants go out unscored, not as a 500.
    Used by /v1/generate (all variants) and /v1/score (one script), so both give equal scores.
    """
    try:
        weights = weights_for_metric(optimize_for, scorer.metric_names)
        scores = []
        for script in scripts:
            out = scorer.score_script(without_auto_captions(script), weights)
            scores.append(VariantScore(score=out["score"], percentiles=out["percentiles"],
                                       weights=weights))
        return scores
    except Exception:
        log.exception("scoring failed -- variants will be unscored")
        return None


def build_variants(scripts: list[Script], brief: Brief, scorer=None,
                   keep: int | None = None) -> list[Variant]:
    """Score (when possible), sort best first, keep the best `keep` (all if None), label A, B, C.

    Unscored (no model, or scoring failed) the first `keep` in generation order are kept:
    the model gives no reason to prefer any one of them.
    """
    scores = score_variants(scripts, brief.optimize_for, scorer) if scorer is not None else None
    if scores is None:  # no model loaded, or scoring failed: keep generation order
        scores = [None] * len(scripts)
        order = list(range(len(scripts)))
    else:
        order = sorted(range(len(scripts)), key=lambda i: scores[i].score, reverse=True)

    labels = string.ascii_uppercase
    # captions are added after scoring, so they never change a score
    return [Variant(id=labels[rank], script=add_captions(scripts[i]), score=scores[i])
            for rank, i in enumerate(order[:keep])]
