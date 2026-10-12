"""
manifest.py -- create and read the manifest.json that every stage writes.

Purpose : The manifest is our data-versioning evidence (plan 2.2 / 3.5 / M2.12):
          which stage produced the data, from which input version, with which
          parameters and code version, and how many rows came out. Chaining
          input_version -> data_version across stages gives the data lineage.
Inputs  : Stage info passed by the caller; GIT_COMMIT env var (set by Makefile/CI).
Outputs : <output_dir>/manifest.json (local or gs://, via io_utils).
Run     : Not a script. Typical use at the end of a stage:

    from shared.manifest import build_manifest, write_manifest
    m = build_manifest(stage="preprocess", data_version="v1", input_version="raw/v1",
                       params={"min_views": 1000}, row_counts={"train": 18000},
                       output_files=["train.parquet"])
    write_manifest(m, data_path("processed", "v1"))
"""

from __future__ import annotations

import os
import subprocess
from datetime import UTC, datetime

from shared.io_utils import read_json, write_json
from shared.schemas import Manifest


def current_git_commit() -> str:
    """Short commit sha. Containers have no .git, so GIT_COMMIT env var comes first."""
    sha = os.getenv("GIT_COMMIT", "").strip()
    if sha:
        return sha[:7]
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, timeout=5, check=True,
        )
        return out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def build_manifest(
    stage: str,
    data_version: str,
    input_version: str | None,
    params: dict | None = None,
    row_counts: dict[str, int] | None = None,
    output_files: list[str] | None = None,
    extra: dict | None = None,
) -> Manifest:
    return Manifest(
        stage=stage,
        data_version=data_version,
        input_version=input_version,
        git_commit=current_git_commit(),
        created_at=datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        params=params or {},
        row_counts=row_counts or {},
        output_files=output_files or [],
        extra=extra or {},
    )


def write_manifest(manifest: Manifest, output_dir: str) -> str:
    """Write manifest.json into output_dir (a path from io_utils.data_path). Returns its path."""
    path = output_dir.rstrip("/") + "/manifest.json"
    write_json(manifest.model_dump(), path)
    return path


def read_manifest(output_dir: str) -> Manifest:
    return Manifest.model_validate(read_json(output_dir.rstrip("/") + "/manifest.json"))
