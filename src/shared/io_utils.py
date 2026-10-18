"""
io_utils.py -- one set of read/write helpers for local disk and Google Cloud Storage.

Purpose : Stages never build paths by hand. They call data_path("processed", "v1",
          "train.parquet") and get either ./data/processed/v1/train.parquet
          (STORAGE_MODE=local) or gs://<GCS_BUCKET>/processed/v1/train.parquet
          (STORAGE_MODE=gcs). Switching between laptop and cloud = change one env var.
Inputs  : Env vars STORAGE_MODE (local|gcs), DATA_ROOT (default "data"), GCS_BUCKET.
Outputs : Files on local disk or in GCS.
Run     : Not a script. Import it:
              from shared.io_utils import data_path, read_parquet, write_parquet
Auth    : gcs mode uses Application Default Credentials (VM service account, or
          `gcloud auth application-default login` on a laptop). No key files.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterable
from typing import Any

import fsspec
import pandas as pd


# -----------------------------------------------------------------------------
# 1. Where does data live?
# -----------------------------------------------------------------------------
def storage_mode() -> str:
    mode = os.getenv("STORAGE_MODE", "local").strip().lower()
    if mode not in ("local", "gcs"):
        raise ValueError(f"STORAGE_MODE must be 'local' or 'gcs', got {mode!r}")
    return mode


def data_root() -> str:
    """Root that every relative data path hangs off."""
    if storage_mode() == "gcs":
        bucket = os.getenv("GCS_BUCKET", "").strip()
        if not bucket:
            raise ValueError("STORAGE_MODE=gcs but GCS_BUCKET is not set")
        return f"gs://{bucket}"
    return os.getenv("DATA_ROOT", "data").rstrip("/\\")


def data_path(*parts: str) -> str:
    """data_path("raw", "v1", "metadata.parquet") -> '<root>/raw/v1/metadata.parquet'."""
    clean = [str(p).strip("/\\") for p in parts if str(p)]
    return "/".join([data_root(), *clean])


def _ensure_parent(path: str) -> None:
    # GCS has no real folders; only local paths need their directory created.
    if not path.startswith("gs://"):
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)


def exists(path: str) -> bool:
    fs, _, paths = fsspec.get_fs_token_paths(path)
    return fs.exists(paths[0])


# -----------------------------------------------------------------------------
# 2. Parquet (tabular data between stages)
# -----------------------------------------------------------------------------
def read_parquet(path: str, **kwargs) -> pd.DataFrame:
    return pd.read_parquet(path, **kwargs)  # pandas + gcsfs understand gs:// directly


def write_parquet(df: pd.DataFrame, path: str, **kwargs) -> None:
    _ensure_parent(path)
    df.to_parquet(path, index=False, **kwargs)


# -----------------------------------------------------------------------------
# 3. JSON / JSONL (manifests, stats, briefs, preference pairs)
# -----------------------------------------------------------------------------
def read_json(path: str) -> Any:
    with fsspec.open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def write_json(obj: Any, path: str) -> None:
    _ensure_parent(path)
    with fsspec.open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def read_jsonl(path: str) -> list[dict]:
    with fsspec.open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(rows: Iterable[dict], path: str) -> int:
    """Write one JSON object per line. Returns the number of rows written."""
    _ensure_parent(path)
    n = 0
    with fsspec.open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
    return n


# -----------------------------------------------------------------------------
# 4. joblib (fitted sklearn models, e.g. scorer/<version>/model.joblib)
# -----------------------------------------------------------------------------
# joblib is imported inside the functions so containers that never touch a model
# (ingestion, preprocess) do not need it installed.
def read_joblib(path: str) -> Any:
    import joblib

    with fsspec.open(path, "rb") as f:
        return joblib.load(f)


def write_joblib(obj: Any, path: str) -> None:
    import joblib

    _ensure_parent(path)
    with fsspec.open(path, "wb") as f:
        joblib.dump(obj, f)
