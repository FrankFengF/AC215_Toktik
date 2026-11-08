"""
preprocess.py - M2.6 preprocess

Purpose: clean the raw TikTok metadata, build the text input for the reward model
         (caption + hashtags + on-screen text + transcript), compute likes / comments /
         shares / saves per view, and split train/val/test by creator.
Inputs:  raw/<version>/metadata.parquet, config/pipeline.yaml, .env
Outputs: processed/<version>/videos.parquet   every kept video
         processed/<version>/modeling.parquet  the modeling subset (shared/subset.py)
         processed/<version>/manifest.json
         (<version> is PROCESSED_VERSION when set, e.g. by the Vertex pipeline)
Run:     uv run --project src/preprocess python src/preprocess/preprocess.py
"""

import json
import os
import sys

import numpy as np
import pandas as pd

# so `shared` can be imported when running from the repo root
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from shared.config import data_version, load_config, processed_version, sample_n
from shared.io_utils import data_path, read_parquet, write_parquet
from shared.manifest import build_manifest, write_manifest
from shared.subset import MODELING_FILE, select_modeling_rows

OUTPUT_FILE = "videos.parquet"
# columns we need from raw (skip "comments", it's big and we don't use it)
RAW_COLUMNS = ["video_id", "web_url", "creator", "transcript", "description", "hashtags",
               "sticker_text", "engagement_metrics", "date_posted", "language",
               "duration_ms", "is_ai_generated", "is_ad"]


# ---- 1. parse raw columns ----
def _json(value, default):
    # some raw columns are JSON strings
    if not isinstance(value, str) or not value.strip():
        return default
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return default


def _clean_str(value):
    return value.strip() if isinstance(value, str) else ""


def parse_raw(raw, metrics, views_col):
    eng = raw["engagement_metrics"].map(lambda v: _json(v, {}))
    lang = raw["language"].map(lambda v: _json(v, {}))

    df = pd.DataFrame({
        "video_id": raw["video_id"].astype(str),
        "web_url": raw["web_url"],
        "creator": raw["creator"].astype(str),
        "date_posted": pd.to_datetime(raw["date_posted"], utc=True, errors="coerce"),
        "duration_s": raw["duration_ms"] / 1000.0,
        "is_ai_generated": raw["is_ai_generated"].fillna(False).astype(bool),
        "is_ad": raw["is_ad"].fillna(False).astype(bool),
        "desc_language": lang.map(lambda d: d.get("desc_language")),
        "audio_language": lang.map(lambda d: d.get("original_audio_language")),
        "description": raw["description"].map(_clean_str),
        "transcript": raw["transcript"].map(_clean_str),
        "hashtags": raw["hashtags"].map(lambda v: " ".join(f"#{h}" for h in _json(v, []))),
        "sticker_text": raw["sticker_text"].map(
            lambda v: " | ".join(s.strip() for s in _json(v, []) if isinstance(s, str))),
    })
    df["views"] = eng.map(lambda d: d.get(views_col)).astype("float")
    for name, col in metrics.items():  # e.g. likes <- like_count
        df[name] = eng.map(lambda d, c=col: d.get(c)).astype("float")
    return df


# ---- 2. build text (missing transcripts are kept) ----
def word_count(s):
    return s.str.split().str.len().fillna(0).astype(int)


def build_text(df):
    df = df.copy()
    df["transcript_words"] = word_count(df["transcript"])
    df["has_transcript"] = df["transcript_words"] > 0

    def compose(row):
        parts = [("CAPTION", row.description), ("HASHTAGS", row.hashtags),
                 ("ON-SCREEN", row.sticker_text), ("TRANSCRIPT", row.transcript)]
        return "\n".join(f"[{label}] {text}" for label, text in parts if text)

    df["text"] = df.apply(compose, axis=1)
    # word count without the [LABEL] tags
    content = df["description"] + " " + df["hashtags"] + " " + df["sticker_text"] + " " \
        + df["transcript"]
    df["text_words"] = word_count(content)
    return df


# ---- 3. filters ----
def apply_filters(df, f, metrics):
    counts = {"parsed": len(df)}  # row count after each step, goes into the manifest

    def keep(mask, name):
        nonlocal df
        df = df[mask].copy()
        counts[name] = len(df)

    keep(~df["video_id"].duplicated(), "after_dedupe")
    keep(df["views"].notna() & df[metrics].notna().all(axis=1), "after_counts_present")
    keep(df["views"] >= f["min_views"], "after_min_views")
    # more likes/shares than views doesn't make sense -> bad data
    keep((df[metrics].le(df["views"], axis=0)).all(axis=1), "after_counts_le_views")
    langs = set(f["languages"])
    keep(df["desc_language"].isin(langs) | df["audio_language"].isin(langs), "after_language")
    keep(df["duration_s"].between(f["min_duration_s"], f["max_duration_s"]), "after_duration")
    if f["exclude_ai_generated"]:
        keep(~df["is_ai_generated"], "after_not_ai")
    keep(df["text_words"] >= f["min_text_words"], "after_min_text")
    return df, counts


# ---- 4. rates ----
def add_rates(df, metrics):
    df = df.copy()
    for m in metrics:
        df[f"{m}_rate"] = df[m] / df["views"]
        # +1 so videos with 0 comments don't give log(0)
        df[f"{m}_log_rate"] = np.log10((df[m] + 1) / df["views"])
    return df


def add_marketing_flag(df, keywords):
    hay = (df["description"] + " " + df["hashtags"]).str.lower()
    df = df.copy()
    df["is_marketing"] = hay.apply(lambda s: any(k.lower() in s for k in keywords))
    return df


# ---- 5. split by creator ----
def split_by_creator(df, train, val, seed):
    # shuffle creators, then assign whole creators to train/val/test
    creators = np.array(sorted(df["creator"].unique()))
    rng = np.random.default_rng(seed)
    rng.shuffle(creators)
    n = len(creators)
    n_train, n_val = round(n * train), round(n * val)
    split_of = {c: "train" for c in creators[:n_train]}
    split_of.update({c: "val" for c in creators[n_train:n_train + n_val]})
    split_of.update({c: "test" for c in creators[n_train + n_val:]})
    return df["creator"].map(split_of)


# ---- 6. main ----
def main():
    cfg = load_config()
    version = data_version(cfg)
    f, eng, sp = cfg["filters"], cfg["engagement"], cfg["split"]
    metric_names = list(eng["metrics"].keys())

    in_dir = data_path("raw", version)
    raw = read_parquet(f"{in_dir}/metadata.parquet", columns=RAW_COLUMNS)
    n = sample_n()
    if n is not None and n < len(raw):
        raw = raw.sample(n=n, random_state=sp["seed"]).reset_index(drop=True)
    print(f"[preprocess] read {len(raw):,} rows from {in_dir}")

    df = parse_raw(raw, eng["metrics"], eng["views_column"])
    df = build_text(df)
    df, counts = apply_filters(df, f, metric_names)
    df = add_rates(df, metric_names)
    df = add_marketing_flag(df, cfg["marketing"]["keywords"])
    df["split"] = split_by_creator(df, sp["train"], sp["val"], sp["seed"])
    df = df.sort_values("video_id").reset_index(drop=True)

    for step, c in counts.items():
        print(f"[preprocess]   {step:<22} {c:>7,}")
    split_counts = df["split"].value_counts().to_dict()
    print(f"[preprocess] splits: {split_counts}, "
          f"has_transcript: {df['has_transcript'].mean():.1%}")

    # the modeling subset (transcript >= 15 words), saved once here so every
    # modeling stage loads the same rows instead of filtering on its own
    modeling, subset_info = select_modeling_rows(df, cfg)
    modeling_splits = modeling["split"].value_counts().to_dict()
    print(f"[preprocess] modeling subset: {len(df):,} -> {len(modeling):,} rows "
          f"{modeling_splits}")

    out_dir = data_path("processed", processed_version(version))
    write_parquet(df, f"{out_dir}/{OUTPUT_FILE}")
    write_parquet(modeling, f"{out_dir}/{MODELING_FILE}")
    manifest = build_manifest(
        stage="preprocess",
        data_version=version,
        input_version=f"raw/{version}",
        params={"filters": f, "metrics": eng["metrics"], "targets": eng["targets"],
                "split": sp, "sample_n": n},
        row_counts={**counts, **{f"split_{k}": int(v) for k, v in split_counts.items()},
                    "has_transcript": int(df["has_transcript"].sum()),
                    "creators": int(df["creator"].nunique()),
                    "modeling_rows": len(modeling),
                    **{f"modeling_{k}": int(v) for k, v in modeling_splits.items()}},
        output_files=[OUTPUT_FILE, MODELING_FILE],
        # load_modeling_rows() checks this against the config before using the file
        extra={"columns": list(df.columns), "modeling_subset": subset_info},
    )
    print(f"[preprocess] saved {len(df):,} rows to {out_dir}/{OUTPUT_FILE}")
    print(f"[preprocess] saved {len(modeling):,} rows to {out_dir}/{MODELING_FILE}")
    print(f"[preprocess] manifest: {write_manifest(manifest, out_dir)}")


if __name__ == "__main__":
    main()
