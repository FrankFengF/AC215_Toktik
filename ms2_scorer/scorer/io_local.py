"""
io_local.py - minimal, self-contained config and IO helpers

Purpose : keep this folder runnable on its own. In the main repo these helpers
          live in src/shared/{config,io_utils,manifest}.py; this is a trimmed
          copy of only what the scorer needs, so the folder can be synced to a
          VM and run without the rest of the tree.
Inputs  : config.yaml next to this folder; env vars DATA_ROOT, DATA_VERSION, SAMPLE_N
Outputs : none directly
Run     : not a script

NOTE when this folder is merged back into src/scorer/, delete this module and
import from shared/ instead -- do not keep two copies of the same helpers.
"""

import json
import os
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent


# ---- 1. config --------------------------------------------------------------
def load_config(path=None):
    path = path or os.getenv("CONFIG_PATH") or (ROOT / "config.yaml")
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def data_version(cfg):
    """Env var wins over the yaml, so one checkout can produce several versions."""
    return os.getenv("DATA_VERSION", "").strip() or str(cfg["data_version"])


def sample_n():
    """SAMPLE_N empty -> None (use every row). Required of every stage."""
    raw = os.getenv("SAMPLE_N", "").strip()
    return int(raw) if raw else None


# ---- 2. paths and IO --------------------------------------------------------
def data_root():
    return os.getenv("DATA_ROOT", "data").rstrip("/\\")


def data_path(*parts):
    """data_path("processed", "v1") -> '<root>/processed/v1'."""
    clean = [str(p).strip("/\\") for p in parts if str(p)]
    return "/".join([data_root(), *clean])


def read_parquet(path, **kw):
    return pd.read_parquet(path, **kw)


def write_json(obj, path):
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


# ---- 3. manifest ------------------------------------------------------------
# Every stage records where its input came from and which code produced it, so
# the chain input_version -> data_version is the data lineage.
def current_git_commit():
    sha = os.getenv("GIT_COMMIT", "").strip()
    if sha:
        return sha[:7]
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                             capture_output=True, text=True, timeout=5, check=True)
        return out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def build_manifest(stage, data_version, input_version, params=None,
                   row_counts=None, output_files=None, extra=None):
    return {
        "stage": stage,
        "data_version": data_version,
        "input_version": input_version,
        "git_commit": current_git_commit(),
        "created_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "params": params or {},
        "row_counts": row_counts or {},
        "output_files": output_files or [],
        "extra": extra or {},
    }


def write_manifest(manifest, output_dir):
    path = output_dir.rstrip("/") + "/manifest.json"
    write_json(manifest, path)
    return path
