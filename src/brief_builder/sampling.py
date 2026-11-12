"""
sampling.py -- which videos become briefs (plan M2.7.1, revised).

Purpose : pick n_train / n_val / n_test videos out of the modeling subset so that
          preference_builder (M2.8) can actually find pairs in them.
Why not the plan's rule : the plan says "prefer is_marketing". On this corpus that
          is vacuous -- 128 of 7,270 train rows match and `is_ad` is false
          everywhere -- so it becomes a keep-all quota rather than a sort key, and
          the real sort is on the OBSERVED score (docs/decisions.md 2026-10-23).
What the sample has to guarantee : pairs are built between a high and a low video
          inside one topic cluster, so a flat random sample spends most of its
          budget on the middle of the distribution, where no pair can be made.
          Sampling the tails of `z` is what makes the budget produce pairs.
Inputs  : the scored modeling subset (shared/observed_score.py has added
          `<metric>_z`), config `brief_builder`.
Outputs : the chosen rows, plus a dict describing the choice for the manifest.
Run     : Not a script.
              from brief_builder.sampling import apply_duration_band, select_videos
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from brief_builder.scripts import latin_word_fraction, length_for_duration


def apply_duration_band(df: pd.DataFrame, bands: dict) -> tuple[pd.DataFrame, dict]:
    """Keep only videos a `Brief.length_s` can honestly describe; add `length_s`."""
    lengths = df["duration_s"].map(lambda d: length_for_duration(d, bands))
    keep = lengths.notna()
    out = df[keep].copy()
    out["length_s"] = lengths[keep].astype(int)
    info = {"bands": {str(k): list(v) for k, v in bands.items()},
            "rows_in": len(df), "rows_out": len(out),
            "by_length": {str(k): int(v) for k, v in out["length_s"].value_counts().items()}}
    return out, info


def filter_latin_script(df: pd.DataFrame, min_fraction: float) -> tuple[pd.DataFrame, dict]:
    """Drop videos whose transcript is not mostly Latin script.

    0.25% of the modeling subset (22 of 8,919 rows): an English caption over Urdu,
    Korean or Arabic speech, which preprocess keeps because it matches on caption
    OR audio language. Making them into "English" training scripts would teach the
    generator to answer an English brief in another language.
    """
    if min_fraction <= 0:
        return df, {"min_latin_word_fraction": min_fraction, "rows_in": len(df),
                    "rows_out": len(df), "dropped": 0}
    frac = df["transcript"].map(latin_word_fraction)
    out = df[frac >= min_fraction]
    return out, {"min_latin_word_fraction": min_fraction, "rows_in": len(df),
                 "rows_out": len(out), "dropped": int(len(df) - len(out))}


# The fields render_request puts in the prompt; hashtags are only screened (they are
# copied back into the Script, so masking them would break the subset check).
SCREENED_FIELDS = ("description", "hashtags", "transcript")
REDACTED_FIELDS = ("description", "transcript")


def screen_content(df: pd.DataFrame, cf) -> tuple[pd.DataFrame, list[dict], dict]:
    """Drop videos that hit a blocking category; mask personal data in the rest.

    Runs before sampling, so skipped videos do not eat the split quotas, and before
    any generator call, so nothing that fails the screen is ever sent to a cloud LLM.
    The masked transcript replaces the original in the row, so the fidelity check in
    build_record compares the script with exactly the text the model was given.
    Returns (kept rows, one {video_id, split, categories} per skipped video, info).
    """
    info = {"enabled": cf.enabled, "rows_in": len(df)}
    if not cf.enabled or df.empty:
        return df, [], {**info, "rows_out": len(df), "skipped": 0}

    def hits(row, which):
        found = set()
        for col in SCREENED_FIELDS:
            found.update(which(row.get(col)))
        return sorted(found)

    blocked = df.apply(lambda r: hits(r, cf.blocked), axis=1)
    skip = blocked.map(bool)
    skipped = [{"video_id": str(r["video_id"]), "split": str(r["split"]), "categories": cats}
               for (_, r), cats in zip(df[skip].iterrows(), blocked[skip], strict=True)]
    out = df[~skip].copy()

    # count-only categories (profanity) are reported, never acted on
    counted = (out.apply(lambda r: [c for c in hits(r, cf.categories) if c in cf.count_only],
                         axis=1) if not out.empty else pd.Series(dtype=object))
    redactions: dict[str, int] = {}
    for col in REDACTED_FIELDS:
        if col not in out:
            continue
        masked = out[col].map(cf.redact)
        out[col] = masked.map(lambda t: t[0])
        for _, counts in masked:
            for kind, n in counts.items():
                redactions[kind] = redactions.get(kind, 0) + n

    by_category: dict[str, int] = {}
    for cats in blocked[skip]:
        for c in cats:
            by_category[c] = by_category.get(c, 0) + 1
    return out, skipped, {
        **info, "rows_out": len(out), "skipped": len(skipped),
        "skipped_by_category": by_category,
        "kept_with_count_only": {c: int(counted.map(lambda cs, c=c: c in cs).sum())
                                 for c in cf.count_only},
        "redacted": redactions,
    }


def cap_per_creator(df: pd.DataFrame, column: str, max_per_creator: int,
                    rng: np.random.Generator, already: pd.Series | None = None) -> pd.DataFrame:
    """At most n videos per creator, the most extreme on `column` first.

    A handful of prolific accounts would otherwise take a large share of the
    budget, and their videos are the ones most likely to be near-duplicates.
    `already` counts rows a creator has contributed through another route (the
    marketing quota), so the cap holds across both.
    """
    if max_per_creator <= 0 or df.empty:
        return df
    order = df.assign(_extreme=df[column].abs(),
                      _tie=rng.random(len(df)))           # seeded, so ties break the same way
    order = order.sort_values(["_extreme", "_tie"], ascending=[False, True])
    rank = order.groupby("creator", sort=False).cumcount()
    spent = (order["creator"].map(already).fillna(0) if already is not None
             else pd.Series(0, index=order.index))
    allowance = (max_per_creator - spent).clip(lower=0)
    return order[rank < allowance].drop(columns=["_extreme", "_tie"])


def _take(pool: pd.DataFrame, n: int, rng: np.random.Generator) -> pd.DataFrame:
    if n <= 0 or pool.empty:
        return pool.iloc[:0]
    n = min(n, len(pool))
    return pool.iloc[rng.choice(len(pool), size=n, replace=False)]


def select_videos(df: pd.DataFrame, quota: int, cfg_bb: dict,
                  rng: np.random.Generator) -> tuple[pd.DataFrame, dict]:
    """Stratified sample of one split: the tails of `z` first, then the middle.

    `z` is the OBSERVED score of the metric DPO trains on (`stratify_on`), never a
    scorer prediction. Marketing rows are kept wholesale first because there are
    so few of them that they cost almost nothing.
    """
    metric = cfg_bb.get("stratify_on", "shares")
    column = f"{metric}_z"
    if column not in df.columns:
        raise KeyError(f"select_videos needs {column}; run shared.observed_score first")
    if quota >= len(df):
        return df, {"stratify_on": metric, "quota": quota, "available": len(df),
                    "note": "quota >= available, every row kept"}

    # Marketing rows are taken BEFORE the creator cap -- there are so few of them
    # that the cap would otherwise quietly drop most of the quota it is meant to
    # protect -- and they then count against their creator's allowance.
    chosen, rest, spent = [], df, None
    if cfg_bb.get("keep_all_marketing", True) and "is_marketing" in df.columns:
        mk = df[df["is_marketing"].fillna(False).astype(bool)]
        taken_mk = _take(mk, quota, rng)
        chosen.append(taken_mk)
        rest = df.loc[df.index.difference(taken_mk.index)]
        spent = taken_mk["creator"].value_counts()

    pool = cap_per_creator(rest, column, int(cfg_bb.get("max_videos_per_creator", 0)),
                           rng, already=spent)
    after_cap = len(pool)

    remaining = quota - sum(len(c) for c in chosen)
    lo_t, hi_t = pool[column].quantile([0.30, 0.70]) if len(pool) else (0.0, 0.0)
    strata = {"low": pool[pool[column] <= lo_t],
              "high": pool[pool[column] >= hi_t]}
    strata["mid"] = pool.drop(index=strata["low"].index.union(strata["high"].index))

    tail = float(cfg_bb.get("tail_quota", 0.8))
    half = round(remaining * tail / 2)
    want = {"low": half, "high": half}
    want["mid"] = remaining - want["low"] - want["high"]

    taken = {name: _take(strata[name], want[name], rng) for name in ("low", "high", "mid")}
    chosen.extend(taken.values())

    # A short stratum spills into whatever is left of the pool, so the quota is
    # still met. `pool` no longer holds the marketing rows, hence the difference
    # rather than a drop (which would raise on indices already removed).
    short = quota - sum(len(c) for c in chosen)
    if short > 0:
        used = pool.index.intersection(
            pd.Index(np.concatenate([c.index.to_numpy() for c in chosen if len(c)]))
            if any(len(c) for c in chosen) else pd.Index([]))
        chosen.append(_take(pool.loc[pool.index.difference(used)], short, rng))

    out = pd.concat(chosen).sort_values("video_id")
    info = {"stratify_on": metric, "quota": quota, "available": len(df),
            "after_creator_cap": after_cap,
            "tail_quota": tail,
            "taken": {name: len(c) for name, c in taken.items()},
            "marketing_kept": int(out["is_marketing"].sum()) if "is_marketing" in out else 0,
            "selected": len(out), "creators": int(out["creator"].nunique())}
    return out, info
