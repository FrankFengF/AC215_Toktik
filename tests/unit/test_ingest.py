"""
Tests for data_ingestion/ingest.py (download is faked, no network)
Run: uv run pytest tests/unit/test_ingest.py -q
"""

import pandas as pd

from data_ingestion import ingest
from shared.io_utils import read_json


def make_fake_snapshot(tmp_path, n_rows=10):
    snap = tmp_path / "snapshot"
    snap.mkdir()
    df = pd.DataFrame({"video_id": range(n_rows), "creator": ["a"] * n_rows})
    df.to_parquet(snap / "metadata.parquet")
    return str(snap)


def test_sample_rows():
    df = pd.DataFrame({"x": range(100)})
    a = ingest.sample_rows(df, 10, seed=42)
    b = ingest.sample_rows(df, 10, seed=42)
    assert len(a) == 10 and a.equals(b)
    assert ingest.sample_rows(df, None, seed=42) is df
    assert len(ingest.sample_rows(df, 1000, seed=42)) == 100


def test_main(tmp_path, monkeypatch):
    snap = make_fake_snapshot(tmp_path)
    monkeypatch.setattr(ingest, "download_snapshot", lambda *a, **k: (snap, "abc123"))
    monkeypatch.setenv("STORAGE_MODE", "local")
    monkeypatch.setenv("DATA_ROOT", str(tmp_path / "data"))
    monkeypatch.setenv("DATA_VERSION", "vtest")
    monkeypatch.setenv("SAMPLE_N", "4")

    ingest.main()

    out = tmp_path / "data" / "raw" / "vtest"
    assert len(pd.read_parquet(out / "metadata.parquet")) == 4
    manifest = read_json(str(out / "manifest.json"))
    assert manifest["stage"] == "data_ingestion"
    assert manifest["row_counts"] == {"source": 10, "output": 4}
    assert manifest["extra"]["hf_revision"] == "abc123"
