"""
Tests for preprocess/preprocess.py on a small fake raw table
Run: uv run pytest tests/unit/test_preprocess.py -q
"""

import json

import numpy as np
import pandas as pd
import pytest

from preprocess import preprocess as pp
from shared.config import load_config

METRICS = {"likes": "like_count", "comments": "comment_count",
           "shares": "share_count", "saves": "collect_count"}
LONG_TRANSCRIPT = " ".join(["word"] * 20)


def raw_row(vid, creator="alice", views=10_000, likes=1_000, transcript=LONG_TRANSCRIPT,
             desc="Glow serum review for dull skin", lang="en", duration_ms=30_000,
             ai=False):
    return {
        "video_id": vid, "web_url": f"https://t/{vid}", "creator": creator,
        "transcript": transcript, "description": desc,
        "hashtags": json.dumps(["skincare"]), "sticker_text": json.dumps(["day 1"]),
        "engagement_metrics": json.dumps({"play_count": views, "like_count": likes,
                                          "comment_count": 10, "share_count": 99,
                                          "collect_count": 5}),
        "date_posted": "2024-03-27 05:50:09+00:00",
        "language": json.dumps({"desc_language": lang, "original_audio_language": None}),
        "duration_ms": duration_ms, "is_ai_generated": ai, "is_ad": False,
    }


@pytest.fixture
def cfg():
    return load_config()


def run(rows, cfg):
    f = cfg["filters"]
    df = pp.parse_raw(pd.DataFrame(rows), METRICS, "play_count")
    df = pp.build_text(df)
    return pp.apply_filters(df, f, list(METRICS))


def test_build_text(cfg):
    df, _ = run([raw_row(1), raw_row(2, transcript=None), raw_row(3, transcript="la la")],
                 cfg)
    assert list(df["has_transcript"]) == [True, False, True]
    assert "[TRANSCRIPT]" in df["text"].iloc[0]
    assert "[TRANSCRIPT]" not in df["text"].iloc[1]
    assert "[TRANSCRIPT] la la" in df["text"].iloc[2]
    assert df["text"].iloc[1].startswith("[CAPTION] Glow serum")
    assert "#skincare" in df["text"].iloc[1]


def test_filters(cfg):
    rows = [
        raw_row(1),
        raw_row(1),  # duplicate
        raw_row(2, views=10),  # low views
        raw_row(3, likes=50_000),  # likes > views
        raw_row(4, lang="es"),  # not english
        raw_row(5, duration_ms=500_000),  # too long
        raw_row(6, ai=True),  # ai
        raw_row(7, transcript=None, desc="hi"),  # text too short
    ]
    df, counts = run(rows, cfg)
    assert list(df["video_id"]) == ["1"]
    assert counts["parsed"] == 8 and counts["after_dedupe"] == 7
    assert counts["after_min_text"] == 1


def test_rates():
    df = pd.DataFrame({"views": [1000.0], "likes": [100.0], "comments": [0.0]})
    out = pp.add_rates(df, ["likes", "comments"])
    assert out["likes_rate"].iloc[0] == pytest.approx(0.1)
    assert out["comments_rate"].iloc[0] == 0
    assert np.isfinite(out["comments_log_rate"].iloc[0])


@pytest.mark.parametrize("value", ["{not json", "", "   ", None, 3.5])
def test_json_falls_back_to_the_default_on_bad_input(value):
    assert pp._json(value, {"fallback": True}) == {"fallback": True}


def test_row_with_broken_engagement_json_is_filtered_out(cfg):
    rows = [raw_row("ok"), {**raw_row("broken"), "engagement_metrics": "{not json"}]
    df, _ = run(rows, cfg)
    assert list(df["video_id"]) == ["ok"]


def test_marketing_flag_matches_caption_and_hashtags_case_insensitively():
    df = pd.DataFrame({"description": ["LINK IN BIO for more", "just a dance", ""],
                       "hashtags": ["", "", "#TikTokShop"]})
    out = pp.add_marketing_flag(df, ["Link In Bio", "tiktokshop"])
    assert out["is_marketing"].tolist() == [True, False, True]
    assert "is_marketing" not in df  # the input is left alone


def test_split_by_creator():
    df = pd.DataFrame({"creator": [f"c{i % 50}" for i in range(500)]})
    split = pp.split_by_creator(df, train=0.8, val=0.1, seed=42)
    assert set(split) == {"train", "val", "test"}
    assert df.assign(split=split).groupby("creator")["split"].nunique().max() == 1
    assert split.equals(pp.split_by_creator(df, train=0.8, val=0.1, seed=42))
