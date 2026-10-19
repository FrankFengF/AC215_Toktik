"""
scoring.py - attach engagement scores to generated variants (plan M2.13)

Purpose: load the M2.9 scorer once if its model file exists, then score each
         variant with weights taken from Brief.optimize_for. Without a model file
         the API still works and returns unscored variants (score = None), so
         `make app` runs on a fresh clone with no data.
Inputs:  scorer/<SCORER_VERSION>/model.joblib via shared.io_utils
         (SCORER_VERSION defaults to DATA_VERSION, i.e. v1)
Outputs: list[shared.schemas.Variant], best score first
Run:     not a script; used by api_service/main.py
"""

import logging
import os
import string

from scorer.score import MODEL_FILE, EngagementScorer, weights_for_metric
from shared.config import data_version, load_config
from shared.io_utils import data_path, exists
from shared.schemas import Brief, Script, Variant, VariantScore

log = logging.getLogger(__name__)


def scorer_version():
    return os.getenv("SCORER_VERSION", "").strip() or data_version(load_config())


def load_scorer():
    """Return (scorer, version), or (None, None) when no usable model file exists."""
    version = scorer_version()
    path = f"{data_path('scorer', version)}/{MODEL_FILE}"
    if not exists(path):
        log.warning("no scorer model at %s -- variants will be unscored", path)
        return None, None
    try:
        return EngagementScorer.load(path), version
    except Exception:  # a corrupt or incompatible pickle must not take the API down
        log.exception("could not load scorer from %s -- variants will be unscored", path)
        return None, None


def build_variants(scripts: list[Script], brief: Brief, scorer=None) -> list[Variant]:
    """Score (when possible), sort best first, then label A, B, C in that order."""
    scores = [None] * len(scripts)
    if scorer is not None:
        weights = weights_for_metric(brief.optimize_for, scorer.metric_names)
        for i, script in enumerate(scripts):
            out = scorer.score_script(script, weights)
            scores[i] = VariantScore(score=out["score"], percentiles=out["percentiles"],
                                     weights=weights)
        order = sorted(range(len(scripts)), key=lambda i: scores[i].score, reverse=True)
    else:
        order = list(range(len(scripts)))

    labels = string.ascii_uppercase
    return [Variant(id=labels[rank], script=scripts[i], score=scores[i])
            for rank, i in enumerate(order)]
