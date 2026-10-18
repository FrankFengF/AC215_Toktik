"""
Unit tests for the M2.10 zero-shot baseline (src/trainer/baseline_generate.py).

Scope: the pure pieces -- video selection, video -> Brief conversion and the
report. Nothing here loads the LLM or torch. Run: uv run pytest tests/unit/test_baseline.py -q
"""

import pandas as pd
import pytest
from pydantic import ValidationError

from trainer import baseline_generate as bg


# ---- 1. selecting the videos ------------------------------------------------
def _pool():
    return pd.DataFrame({
        "video_id": ["a", "b", "c", "d"],
        "creator": ["x", "x", "y", "z"],
    })


def test_rank_is_best_first_and_one_per_creator():
    out = bg.rank_candidates(_pool(), [0.9, 0.95, 0.5, 0.7])
    assert out["video_id"].tolist() == ["b", "d", "c"]  # "a" loses to x's better video


def test_rank_can_keep_several_per_creator():
    out = bg.rank_candidates(_pool(), [0.9, 0.95, 0.5, 0.7], one_per_creator=False)
    assert out["video_id"].tolist() == ["b", "a", "d", "c"]


def test_rank_breaks_ties_by_video_id():
    out = bg.rank_candidates(_pool(), [0.5, 0.5, 0.5, 0.5], one_per_creator=False)
    assert out["video_id"].tolist() == ["a", "b", "c", "d"]


def test_real_text_drops_the_caption():
    df = pd.DataFrame({"text": ["[CAPTION] buy\n[TRANSCRIPT] hello there", None]})
    assert bg.real_text(df).tolist() == ["[TRANSCRIPT] hello there", ""]


# ---- 2. video -> Brief ------------------------------------------------------
@pytest.mark.parametrize("duration, expected", [
    (5, 15), (22, 15), (23, 30), (44, 30), (46, 60), (180, 60),
])
def test_nearest_length(duration, expected):
    assert bg.nearest_length(duration) == expected


def test_truncate_words():
    assert bg.truncate_words("a b c d", 2) == "a b ..."
    assert bg.truncate_words("a b", 5) == "a b"
    assert bg.truncate_words(None, 3) == ""


def test_brief_request_includes_the_video_fields():
    row = {"description": "my caption", "hashtags": "#tag", "sticker_text": "overlay",
           "transcript": "one two three four", "duration_s": 29.6}
    text = bg.render_brief_request(row, max_words=2)
    assert "my caption" in text and "#tag" in text and "overlay" in text
    assert "one two ..." in text and "30 seconds" in text


def test_brief_from_extraction_sets_length_and_metric_in_code():
    b = bg.brief_from_extraction(
        {"product": "Prayer", "product_details": "x", "target_audience": "y",
         "tone": "Emotional", "length_s": 999, "optimize_for": "comments"},
        length_s=60, optimize_for="shares")
    assert (b.length_s, b.optimize_for, b.tone) == (60, "shares", "emotional")


def test_brief_from_extraction_maps_unknown_tone():
    b = bg.brief_from_extraction({"product": "p", "tone": "sarcastic"}, 30, "shares")
    assert b.tone == "informative"


def test_brief_from_extraction_rejects_empty_product():
    with pytest.raises(ValidationError):
        bg.brief_from_extraction({"product": "  "}, 30, "shares")


def test_brief_from_extraction_rejects_non_dict():
    with pytest.raises(TypeError):
        bg.brief_from_extraction(None, 30, "shares")


# ---- 3. report --------------------------------------------------------------
def _row(schema_ok, real, zs, est=30):
    return {
        "json_ok": zs is not None, "schema_ok": schema_ok,
        "brief": {"length_s": 30}, "script": {"estimated_duration_s": est},
        "latency_s": 100.0, "new_tokens": 400,
        "real": {"score": real, "percentiles": {"shares": real}},
        "zero_shot": {"score": zs, "percentiles": {"shares": zs} if zs is not None else {}},
    }


def test_summarize_rates_and_comparison():
    rows = [_row(True, 0.9, 0.95, est=33), _row(False, 0.8, 0.4), _row(False, 0.7, None)]
    rep = bg.summarize(rows, ["shares"])
    assert rep["n"] == 3
    assert rep["json_valid_rate"] == pytest.approx(2 / 3, abs=1e-4)
    assert rep["schema_pass_rate"] == pytest.approx(1 / 3, abs=1e-4)
    assert rep["mean_abs_duration_error_s"] == 3.0       # only the schema-valid row
    assert rep["mean_score"]["zero_shot"] == pytest.approx(0.675)  # None skipped
    assert (rep["zero_shot_beats_real"], rep["n_compared"]) == (1, 2)


def test_summarize_empty():
    rep = bg.summarize([], ["shares"])
    assert rep["n"] == 0 and rep["json_valid_rate"] is None
