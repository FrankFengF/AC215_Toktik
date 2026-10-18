"""
Tests for shared/subset.py -- the modeling subset every modeling stage shares.
Run: uv run pytest tests/unit/test_subset.py -q
"""

import pandas as pd
import pytest

from shared.config import load_config
from shared.subset import select_modeling_rows


def _frame():
    return pd.DataFrame({"video_id": list("abcd"), "transcript_words": [0, 5, 15, 80],
                         "split": ["train", "train", "val", "test"]})


def test_min_words_floor_is_inclusive():
    out, info = select_modeling_rows(_frame(), {"modeling_subset": {
        "require_transcript": True, "min_transcript_words": 15}})
    assert list(out["video_id"]) == ["c", "d"]
    assert info == {"require_transcript": True, "min_transcript_words": 15,
                    "rows_in": 4, "rows_out": 2}


def test_require_transcript_alone_drops_only_empty():
    out, _ = select_modeling_rows(_frame(), {"modeling_subset": {"require_transcript": True}})
    assert list(out["video_id"]) == ["b", "c", "d"]


def test_no_config_keeps_everything():
    out, _ = select_modeling_rows(_frame(), {})
    assert len(out) == 4


def test_split_column_is_kept_unchanged():
    out, _ = select_modeling_rows(_frame(), {"modeling_subset": {"min_transcript_words": 15}})
    assert list(out["split"]) == ["val", "test"]


def test_missing_column_fails_loudly():
    with pytest.raises(KeyError, match="transcript_words"):
        select_modeling_rows(pd.DataFrame({"x": [1]}),
                             {"modeling_subset": {"require_transcript": True}})


def test_repo_config_uses_the_agreed_subset():
    sub = load_config()["modeling_subset"]
    assert sub["require_transcript"] is True and sub["min_transcript_words"] == 15
