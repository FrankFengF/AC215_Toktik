"""
subset.py -- the one definition of "rows a model may learn from".

Purpose : preprocess keeps every video (and flags has_transcript), so the
          dataset stays general. Every MODELING stage -- scorer (M2.9),
          brief_builder (M2.7), preference_builder (M2.8) -- must then train on
          the same subset, or their numbers stop being comparable. They all call
          select_modeling_rows() with config `modeling_subset`, never their own
          filter.
Why     : a Script's voiceover comes from the transcript. Without one,
          brief_builder can only leave the voiceover empty (a format difference
          DPO would learn) or let the LLM invent it (breaks "restructure, do not
          rewrite"); and the scorer has only a caption to read, which a generated
          script never has. See docs/decisions.md 2026-10-18.
Inputs  : a processed videos DataFrame (needs transcript_words), the config dict
Outputs : (filtered DataFrame, info dict for the manifest)
Run     : Not a script.
              from shared.subset import select_modeling_rows
              df, info = select_modeling_rows(df, cfg)
"""

from __future__ import annotations

import pandas as pd


def select_modeling_rows(df: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, dict]:
    sub = cfg.get("modeling_subset") or {}
    require = bool(sub.get("require_transcript", False))
    min_words = int(sub.get("min_transcript_words", 0))

    # ---- 1. build the keep mask ----
    keep = pd.Series(True, index=df.index)
    if require or min_words > 0:
        if "transcript_words" not in df.columns:
            raise KeyError("modeling_subset needs the transcript_words column from preprocess")
        words = df["transcript_words"].fillna(0)
        keep &= words >= max(min_words, 1 if require else 0)

    # ---- 2. apply; the split column is untouched, so creator-disjointness holds ----
    out = df[keep].reset_index(drop=True)
    info = {"require_transcript": require, "min_transcript_words": min_words,
            "rows_in": len(df), "rows_out": len(out)}
    return out, info
