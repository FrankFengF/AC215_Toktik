"""
composite.py - the scorer's one reported metric (docs/decisions.md 2026-11-03)

Purpose: build the composite engagement label and the two pairwise accuracies the
         scorer is selected and reported on.
           label      0.2*pct(likes) + 0.3*pct(comments) + 0.5*pct(shares), each
                      log-rate mapped to its percentile among the TRAIN labels
           rand_pair  share of ALL pairs in a split ordered correctly (primary)
           wc_pair    share of same-creator pairs ordered correctly (constraint:
                      must stay above chance)
         A model's score is the same composite of its own predictions: each
         predicted metric -> percentile among the training predictions, weighted.
Inputs:  frames with <metric>_log_rate and creator; predictions
Outputs: dicts of metrics; used by train_scorer.py and permutation_test.py
Run:     not a script, use `from scorer.composite import ...`

rand_pair is computed exactly over every pair, not sampled, and its interval is a
bootstrap over CREATORS: rows of one creator are not independent, so resampling
pairs or rows would give an interval far too narrow.
"""

import numpy as np

from scorer.normalize import PercentileNormalizer
from scorer.train_scorer import SEED, pairwise_accuracy, spearman, within_creator_spearman


def compose(P, normalizer, metric_names, weights):
    """(n, k) predictions -> one score per row; identical to Scorer.score_texts."""
    total = sum(weights.get(m, 0.0) for m in metric_names)
    if total <= 0:
        raise ValueError(f"weights must sum to something positive, got {weights}")
    return sum(weights.get(m, 0.0) * normalizer.transform_one(m, P[:, i])
               for i, m in enumerate(metric_names)) / total


def fit_label(train, metric_names, weights):
    """The composite LABEL: train-split percentiles of the observed log-rates."""
    Y = np.column_stack([train[f"{m}_log_rate"].to_numpy(dtype=float) for m in metric_names])
    norm = PercentileNormalizer().fit({m: Y[:, i] for i, m in enumerate(metric_names)})

    def label(df):
        Yd = np.column_stack([df[f"{m}_log_rate"].to_numpy(dtype=float) for m in metric_names])
        return compose(Yd, norm, metric_names, weights)
    return label


def _pair_acc(y, p, ii, jj):
    dy, dp = y[ii] - y[jj], p[ii] - p[jj]
    keep = dy != 0                       # tied outcomes cannot be ordered
    if not keep.any():
        return None
    c = (np.sign(dy[keep]) == np.sign(dp[keep])).astype(float)
    c[dp[keep] == 0] = 0.5               # tied prediction: half credit, as in pairwise_accuracy
    return float(c.mean())


def rand_pair_accuracy(y, p):
    """Every pair (i < j) of the split, exactly."""
    ii, jj = np.triu_indices(len(y), k=1)
    return _pair_acc(np.asarray(y, float), np.asarray(p, float), ii, jj)


def rand_pair_ci(y, p, creator, n_boot, seed=SEED):
    """95% creator-bootstrap interval of rand_pair_accuracy, or None."""
    if n_boot <= 0:
        return None
    y, p = np.asarray(y, float), np.asarray(p, float)
    groups = [np.asarray(v) for v in
              creator.reset_index(drop=True).groupby(creator.to_numpy()).indices.values()]
    rng, draws = np.random.default_rng(seed), []
    for _ in range(n_boot):
        idx = np.concatenate([groups[k] for k in rng.integers(0, len(groups), len(groups))])
        ii, jj = np.triu_indices(len(idx), k=1)
        v = _pair_acc(y[idx], p[idx], ii, jj)
        if v is not None:
            draws.append(v)
    if not draws:
        return None
    return [round(float(np.percentile(draws, 2.5)), 4),
            round(float(np.percentile(draws, 97.5)), 4)]


def evaluate_composite(y, p, creator, cfg_eng, n_boot):
    """Both accuracies (with intervals when n_boot > 0) plus the two rhos."""
    rp = rand_pair_accuracy(y, p)
    wc, n_wc, lo, hi = pairwise_accuracy(np.asarray(y, float), np.asarray(p, float),
                                         20_000, creator=creator)
    wc_rho, n_creators = within_creator_spearman(y, p, creator,
                                                 int(cfg_eng["min_creator_videos"]))
    out = {"rand_pair": round(rp, 4) if rp is not None else None,
           "rand_pair_n": len(y) * (len(y) - 1) // 2,
           "wc_pair": round(wc, 4) if wc is not None else None,
           "wc_pair_n": n_wc,
           "spearman": round(spearman(y, p), 4),
           "within_creator_spearman": round(wc_rho, 4),
           "within_creator_n_creators": n_creators,
           "n": len(y)}
    if n_boot:
        out["rand_pair_ci95"] = rand_pair_ci(y, p, creator, n_boot)
        # pairwise_accuracy's own creator bootstrap (300 draws), as everywhere else
        out["wc_pair_ci95"] = ([round(lo, 4), round(hi, 4)] if lo is not None else None)
        # the selection constraint: within-creator ordering above chance
        out["wc_pair_above_chance"] = bool(lo is not None and lo > 0.5)
    return out
