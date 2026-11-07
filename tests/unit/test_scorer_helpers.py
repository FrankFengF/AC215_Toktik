"""
Tests for the scorer's input checks and W&B wrapper.

Scope: failures that would otherwise surface late or silently -- a renamed column, a
sample that empties a split, tracking calls that never reach W&B.
Run: uv run pytest tests/unit/test_scorer_helpers.py -q
"""

import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from scorer import tracking
from scorer import train_scorer as ts

TARGETS = ["likes", "shares"]


def _frame(n=20):
    return pd.DataFrame({"text": ["x"] * n, "split": (["train"] * (n - 2)) + ["val", "test"],
                         "creator": ["c"] * n, "views": [1000.0] * n, "duration_s": [30.0] * n,
                         "likes_log_rate": [-2.0] * n, "shares_log_rate": [-3.0] * n})


# ---- 1. input checks --------------------------------------------------------
def test_check_columns_names_what_is_missing():
    with pytest.raises(KeyError, match="shares_log_rate"):
        ts.check_columns(_frame().drop(columns="shares_log_rate"), TARGETS, TARGETS)


def test_check_columns_returns_only_the_counts_present():
    df = _frame().assign(likes=1.0)
    assert ts.check_columns(df, TARGETS, TARGETS) == ["likes"]


@pytest.mark.parametrize("n", [None, 20, 500])
def test_take_sample_is_a_no_op_without_a_real_limit(n):
    df = _frame()
    assert ts.take_sample(df, n) is df


def test_take_sample_keeps_every_split_and_is_repeatable():
    df = _frame()
    out = ts.take_sample(df, 5)
    assert set(out["split"]) == {"train", "val", "test"}
    assert len(out) < len(df)
    pd.testing.assert_frame_equal(out, ts.take_sample(df, 5))


def test_build_metadata_defaults_the_marketing_flag_to_zero():
    df = _frame(2)
    X = ts.build_metadata(df, pd.Series(["a b #c", None]))
    assert X.shape == (2, len(ts.META_FEATURES))
    i = ts.META_FEATURES.index
    assert X[0, i("n_words")] == 3 and X[0, i("n_hashtags")] == 1
    assert X[1, i("n_words")] == 0
    assert (X[:, i("is_marketing")] == 0).all()
    assert np.isfinite(X).all()


def test_inspect_prints_schema_splits_and_targets(capsys):
    ts.inspect(_frame().assign(has_transcript=True), TARGETS)
    out = capsys.readouterr().out
    assert "likes_log_rate" in out and "=== splits ===" in out and "has_transcript: 100.0%" in out


# ---- 2. W&B wrapper ---------------------------------------------------------
class _FakeWandb:
    """The part of the wandb module tracking.py uses, recording every call."""

    def __init__(self):
        self.init_args, self.logged, self.artifacts = None, [], []
        self.finished = False

    def init(self, **kwargs):
        self.init_args = kwargs
        return SimpleNamespace(url="https://w/run", log=self.logged.append, summary={},
                               log_artifact=self.artifacts.append,
                               finish=lambda: setattr(self, "finished", True))

    def Table(self, dataframe):
        return ("table", len(dataframe))

    def Artifact(self, name, type, metadata):
        files = []
        return SimpleNamespace(name=name, kind=type, files=files, add_file=files.append)


@pytest.fixture
def fake_wandb(monkeypatch):
    fake = _FakeWandb()
    monkeypatch.setitem(sys.modules, "wandb", fake)
    monkeypatch.setenv("WANDB_MODE", "offline")
    return fake


def test_run_uses_the_configured_project_and_reaches_wandb(fake_wandb, tmp_path):
    local = tmp_path / "metrics.json"
    local.write_text("{}")
    sc_cfg = {"wandb": {"project": "p", "entity": "e"}}
    run = tracking.start_run(sc_cfg, "name", "train-scorer", {"a": 1}, tags=("v1",))

    assert run.url == "https://w/run"
    assert fake_wandb.init_args["project"] == "p" and fake_wandb.init_args["entity"] == "e"
    assert fake_wandb.init_args["tags"] == ["v1"]

    run.log({"m": 1})
    run.log_table("t", pd.DataFrame({"a": [1, 2]}))
    run.summary_update({"s": 2})
    assert fake_wandb.logged == [{"m": 1}, {"t": ("table", 2)}]
    assert run._run.summary == {"s": 2}

    run.log_files("scorer", "model", [str(local), "gs://b/model.joblib", "/does/not/exist"])
    assert [a.files for a in fake_wandb.artifacts] == [[str(local)]]  # only real local files

    run.finish()
    assert fake_wandb.finished


def test_no_artifact_when_every_file_is_remote(fake_wandb):
    run = tracking.start_run({}, "name", "train-scorer", {})
    run.log_files("scorer", "model", ["gs://b/model.joblib"])
    assert fake_wandb.artifacts == []


def test_a_failing_wandb_never_stops_training(fake_wandb, monkeypatch, capsys):
    def boom(**kwargs):
        raise RuntimeError("bad key")

    monkeypatch.setattr(fake_wandb, "init", boom)
    run = tracking.start_run({}, "name", "train-scorer", {})
    run.log({"m": 1})  # the stand-in accepts every call
    run.finish()
    assert run.url is None
    assert "continuing untracked" in capsys.readouterr().out
