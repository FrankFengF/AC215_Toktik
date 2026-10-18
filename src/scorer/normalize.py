"""
normalize.py - percentile normalisation of predicted engagement rates

Purpose: turn a predicted log-rate into its percentile among the training
         predictions, so the three metrics can be combined with weights that
         actually mean what they say.
Inputs:  training predictions (fitted once by train_scorer.py)
Outputs: none directly; the fitted object is pickled into model.joblib
Run:     not a script, use `from scorer.normalize import PercentileNormalizer`

Why this lives in its own module
    The fitted normaliser is pickled into model.joblib and unpickled by other
    processes (api_service, evaluator, preference_builder). Pickle records a
    class by import path, so a class defined inside a module that was executed
    as a script is stored as `__main__.PercentileNormalizer` and cannot be found
    anywhere else. A separate module gives it a stable path.

Why percentiles at all
    The three log-rates sit two orders of magnitude apart (medians: likes 14.2%,
    shares 0.30%, comments 0.05%) and their spreads differ by ~3x as well
    (measured on processed/v1: std of shares_log_rate 0.635, comments 0.437,
    likes 0.219). A weighted sum of the raw predictions would therefore be
    dominated by shares whatever the weights say. Ranking each prediction
    against the training distribution puts all three on a shared [0, 1] scale
    first, so a weight of 0.3 really does contribute about 30%.
"""

import numpy as np

SEED = 42


class PercentileNormalizer:
    """Empirical CDF of the training predictions, one table per metric."""

    MAX_POINTS = 10_000  # 10k knots resolve a percentile to 0.01%

    def __init__(self):
        self.tables = {}

    def fit(self, preds):
        """preds: {metric: array of training predictions}."""
        rng = np.random.default_rng(SEED)
        for metric, p in preds.items():
            p = np.sort(np.asarray(p, dtype=float))
            if len(p) > self.MAX_POINTS:
                # subsample after sorting, so the knots still span the full range
                idx = np.sort(rng.choice(len(p), self.MAX_POINTS, replace=False))
                p = p[idx]
            self.tables[metric] = p
        return self

    def transform_one(self, metric, values):
        """Map predictions onto [0, 1] by their rank among the training predictions."""
        if metric not in self.tables:
            raise KeyError(f"no percentile table for metric {metric!r}")
        table = self.tables[metric]
        return np.searchsorted(table, np.asarray(values, dtype=float)) / max(len(table), 1)
