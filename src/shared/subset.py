"""
subset.py -- the one definition of "rows a model may learn from".

Purpose : preprocess keeps every video (and flags has_transcript), so the
          dataset stays general. Every MODELING stage -- scorer (M2.9),
          brief_builder (M2.7), preference_builder (M2.8) -- must then train on
          the same subset, or their numbers stop being comparable.
          preprocess applies select_modeling_rows() once and saves the result as
          processed/<version>/modeling.parquet; modeling stages read that file
          with load_modeling_rows(), never their own filter.
Why     : a Script's voiceover comes from the transcript. Without one,
          brief_builder can only leave the voiceover empty (a format difference
          DPO would learn) or let the LLM invent it (breaks "restructure, do not
          rewrite"); and the scorer has only a caption to read, which a generated
          script never has. See docs/decisions.md 2026-10-18.
Inputs  : a processed videos DataFrame (needs transcript_words), the config dict
Outputs : (filtered DataFrame, info dict for the manifest)
Run     : Not a script.
              from shared.subset import select_modeling_rows, load_modeling_rows
              df, info = select_modeling_rows(df, cfg)        # preprocess
              df, info = load_modeling_rows(cfg, "v1")        # scorer, brief_builder, ...
"""

from __future__ import annotations

import pandas as pd

from shared.io_utils import data_path, read_parquet
from shared.manifest import read_manifest

MODELING_FILE = "modeling.parquet"   # written by preprocess next to videos.parquet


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


def load_modeling_rows(cfg: dict, version: str) -> tuple[pd.DataFrame, dict]:
    """Read processed/<version>/modeling.parquet (the subset preprocess saved).

    The file was filtered with the config preprocess ran with. If
    `modeling_subset` has changed since, the saved rows are stale, so we stop
    here instead of silently training on the old subset.
    """
    in_dir = data_path("processed", version)
    built = read_manifest(in_dir).extra.get("modeling_subset") or {}

    # ---- 1. the saved subset must match the current config ----
    sub = cfg.get("modeling_subset") or {}
    want = {"require_transcript": bool(sub.get("require_transcript", False)),
            "min_transcript_words": int(sub.get("min_transcript_words", 0))}
    have = {k: built.get(k) for k in want}
    if have != want:
        raise ValueError(f"{in_dir}/{MODELING_FILE} was built with {have}, config says "
                         f"{want}: re-run preprocess")

    # ---- 2. load it; `built` (incl. rows_in / rows_out) goes into the caller's manifest ----
    return read_parquet(f"{in_dir}/{MODELING_FILE}"), built
