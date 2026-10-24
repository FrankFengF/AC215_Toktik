"""
Tests for shared/subset.py -- the modeling subset every modeling stage shares.
Run: uv run pytest tests/unit/test_subset.py -q
"""

import pandas as pd
import pytest

from shared.config import load_config
from shared.io_utils import data_path, write_parquet
from shared.manifest import build_manifest, write_manifest
from shared.subset import MODELING_FILE, load_modeling_rows, select_modeling_rows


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


# ---- load_modeling_rows: the file preprocess saves ---------------------------
CFG = {"modeling_subset": {"require_transcript": True, "min_transcript_words": 15}}


@pytest.fixture
def saved_subset(tmp_path, monkeypatch):
    """What preprocess writes: modeling.parquet + a manifest naming its filter."""
    monkeypatch.setenv("STORAGE_MODE", "local")
    monkeypatch.setenv("DATA_ROOT", str(tmp_path))
    out, info = select_modeling_rows(_frame(), CFG)
    out_dir = data_path("processed", "v1")
    write_parquet(out, f"{out_dir}/{MODELING_FILE}")
    write_manifest(build_manifest("preprocess", "v1", "raw/v1",
                                  extra={"modeling_subset": info}), out_dir)
    return out


def test_load_returns_the_saved_rows_and_info(saved_subset):
    df, info = load_modeling_rows(CFG, "v1")
    assert list(df["video_id"]) == ["c", "d"]
    assert (info["rows_in"], info["rows_out"]) == (4, 2)


def test_load_refuses_a_subset_built_with_another_config(saved_subset):
    stale = {"modeling_subset": {"require_transcript": True, "min_transcript_words": 10}}
    with pytest.raises(ValueError, match="re-run preprocess"):
        load_modeling_rows(stale, "v1")
