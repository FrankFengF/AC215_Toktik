"""
observed_score.py -- the one definition of "how well did this video actually do".

Purpose : DPO preference labels come from OBSERVED engagement, never from the
          scorer's prediction (docs/decisions.md 2026-10-23). This module turns a
          raw `<metric>_log_rate` into a score that is comparable across videos:

              adj = y - mu - c_hat        c_hat = n_k/(n_k+lambda) * (mean_k - mu)
              z   = adj / sd(adj)         pct = percentile of z

          `c_hat` is a SHRUNK creator mean. A plain creator residual cannot be
          used on this corpus: 62% of train rows come from creators with a single
          train video, where `y - mean(creator)` is identically 0, so the label is
          degenerate for the majority of rows. Shrinkage keeps one scale for every
          row -- but it does not create information, so `creator_n_videos` travels
          with the score and callers decide how much to trust it.
Why     : creator identity carries 66-75% of the variance of every rate (ICC
          below), and at generation time there is no creator. A label that does
          not remove the creator baseline mostly records which account posted.
Inputs  : a DataFrame with `creator`, `split` and `<metric>_log_rate` columns.
Outputs : the same frame plus `<metric>_adj` / `_z` / `_pct`, `creator_n_videos`,
          `creator_adjusted`; and a stats dict for the manifest, so a downstream
          stage (preference_builder) reads the baselines instead of re-deriving
          them and getting different numbers.
Run     : Not a script.
              from shared.observed_score import add_observed_scores
              df, stats = add_observed_scores(df, ["shares", "comments"], cfg)

Estimated PER SPLIT, over every row of that split -- not over a sample of it.
Splits are creator-disjoint, so a creator's baseline can only come from its own
split, and a baseline estimated on a subsample would move with the sampling.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

LOG_RATE = "{metric}_log_rate"


def variance_components(sub: pd.DataFrame, col: str) -> dict | None:
    """One-way random effects over `creator`: between / within variance and ICC.

    Moment (ANOVA) estimator, so there is nothing to fit and nothing to seed.
    Returns None when the split has fewer than 2 creators or no creator has a
    repeat video -- there is then no creator effect to estimate.
    """
    g = sub.groupby("creator")[col]
    n_k, mean_k = g.size().to_numpy(), g.mean().to_numpy()
    K, N = len(n_k), len(sub)
    if K < 2 or N == K:
        return None
    grand = sub[col].mean()
    ms_between = float((n_k * (mean_k - grand) ** 2).sum()) / (K - 1)
    ms_within = float(((sub[col] - sub["creator"].map(g.mean())) ** 2).sum()) / (N - K)
    n0 = (N - (n_k ** 2).sum() / N) / (K - 1)
    var_creator = max((ms_between - ms_within) / n0, 0.0)
    total = var_creator + ms_within
    return {
        "var_creator": var_creator,
        "var_within": ms_within,
        "icc": var_creator / total if total > 0 else 0.0,
        # lambda = within / between: the n at which a creator's own mean is
        # trusted half way. Small lambda = creators differ a lot = shrink little.
        "shrinkage_lambda": ms_within / var_creator if var_creator > 0 else float("inf"),
    }


def _score_one_split(sub: pd.DataFrame, metrics: list[str], shrink: bool) -> tuple[pd.DataFrame, dict]:
    out = sub.copy()
    counts = out.groupby("creator")["creator"].transform("size")
    out["creator_n_videos"] = counts.astype(int)
    stats = {}
    for m in metrics:
        col = LOG_RATE.format(metric=m)
        if col not in out.columns:
            raise KeyError(f"observed_score needs the {col} column from preprocess")
        y = out[col].astype(float)
        mu = float(y.mean())
        vc = variance_components(out, col)
        lam = vc["shrinkage_lambda"] if (vc and shrink) else float("inf")

        if np.isinf(lam):
            # No usable creator effect (or shrinkage switched off): fall back to
            # the plain deviation from the split mean rather than inventing one.
            c_hat = pd.Series(0.0, index=out.index)
        else:
            creator_mean = out.groupby("creator")[col].transform("mean")
            c_hat = (out["creator_n_videos"] / (out["creator_n_videos"] + lam)) * (creator_mean - mu)

        adj = y - mu - c_hat
        sd = float(adj.std()) or 1.0
        z = adj / sd
        out[f"{m}_adj"] = adj
        out[f"{m}_z"] = z
        out[f"{m}_pct"] = z.rank(pct=True)
        stats[m] = {"mu": mu, "sd_adj": sd, "shrinkage_lambda": None if np.isinf(lam) else lam,
                    **({k: vc[k] for k in ("var_creator", "var_within", "icc")} if vc else {})}
    return out, stats


def add_observed_scores(df: pd.DataFrame, metrics: list[str], cfg: dict
                        ) -> tuple[pd.DataFrame, dict]:
    """Attach the observed score of every metric, estimated within each split.

    `creator_adjusted` says whether the creator baseline rests on more than one
    video; below `min_creator_videos_for_adjustment` the score is a rescaled raw
    deviation and a consumer should treat it as the weaker evidence it is.
    """
    opts = cfg.get("observed_score") or {}
    shrink = bool(opts.get("shrink_creator_mean", True))
    min_videos = int(opts.get("min_creator_videos_for_adjustment", 2))

    pieces, stats = [], {}
    for split, sub in df.groupby("split", sort=True):
        scored, split_stats = _score_one_split(sub, metrics, shrink)
        pieces.append(scored)
        stats[str(split)] = {"n": len(sub), "n_creators": int(sub["creator"].nunique()),
                             "metrics": split_stats}
    out = pd.concat(pieces).loc[df.index]
    out["creator_adjusted"] = out["creator_n_videos"] >= min_videos
    return out, {"shrink_creator_mean": shrink,
                 "min_creator_videos_for_adjustment": min_videos,
                 "estimated_per_split": True, "by_split": stats}
