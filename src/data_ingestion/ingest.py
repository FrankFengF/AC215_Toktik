"""
ingest.py - M2.5 data ingestion

Purpose: download metadata.parquet from the Shofo TikTok dataset on HF (no videos)
         and save it to raw/<version>/ with a manifest. No cleaning here.
Inputs:  config/pipeline.yaml, .env (STORAGE_MODE, DATA_VERSION, SAMPLE_N)
Outputs: raw/<version>/metadata.parquet, raw/<version>/manifest.json
Run:     uv run --project src/data_ingestion python src/data_ingestion/ingest.py
"""

import glob
import os
import sys

import pandas as pd

# so `shared` can be imported when running from the repo root
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from shared.config import data_version, load_config, sample_n
from shared.io_utils import data_path, write_parquet
from shared.manifest import build_manifest, write_manifest

OUTPUT_FILE = "metadata.parquet"


# ---- 1. download ----
def download_snapshot(repo_id, repo_type, revision, allow_patterns):
    # import here so the unit tests don't need huggingface_hub
    from huggingface_hub import HfApi, snapshot_download

    # get the exact commit sha so we can save it in the manifest
    sha = HfApi().repo_info(repo_id, repo_type=repo_type, revision=revision).sha
    local_dir = snapshot_download(repo_id=repo_id, repo_type=repo_type, revision=sha,
                                  allow_patterns=allow_patterns)
    return local_dir, sha


# ---- 2. read parquet ----
def read_snapshot(local_dir):
    files = sorted(glob.glob(os.path.join(local_dir, "**", "*.parquet"), recursive=True))
    if not files:
        raise FileNotFoundError(f"no parquet files in {local_dir}")
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    return df, [os.path.relpath(f, local_dir) for f in files]


# ---- 3. sample (for quick local runs) ----
def sample_rows(df, n, seed):
    if n is None or n >= len(df):
        return df
    return df.sample(n=n, random_state=seed).reset_index(drop=True)


# ---- 4. main ----
def main():
    cfg = load_config()
    ds = cfg["dataset"]
    version = data_version(cfg)
    n = sample_n()

    print(f"[ingest] downloading {ds['hf_repo_id']} @ {ds['revision']}")
    local_dir, sha = download_snapshot(ds["hf_repo_id"], ds["repo_type"],
                                       ds["revision"], ds["allow_patterns"])
    df, source_files = read_snapshot(local_dir)
    n_source = len(df)
    print(f"[ingest] read {n_source:,} rows, {df.shape[1]} columns")

    df = df.drop(columns=[c for c in ds.get("drop_columns", []) if c in df.columns])
    df = sample_rows(df, n, ds["sample_seed"])
    if n is not None:
        print(f"[ingest] SAMPLE_N={n}, kept {len(df):,} rows")

    out_dir = data_path("raw", version)
    write_parquet(df, f"{out_dir}/{OUTPUT_FILE}")

    manifest = build_manifest(
        stage="data_ingestion",
        data_version=version,
        input_version=None,
        params={"sample_n": n, "sample_seed": ds["sample_seed"],
                "allow_patterns": ds["allow_patterns"],
                "drop_columns": ds.get("drop_columns", [])},
        row_counts={"source": n_source, "output": len(df)},
        output_files=[OUTPUT_FILE],
        extra={"hf_repo_id": ds["hf_repo_id"], "hf_revision": sha,
               "source_files": source_files, "columns": list(df.columns)},
    )
    path = write_manifest(manifest, out_dir)
    print(f"[ingest] saved {len(df):,} rows to {out_dir}/{OUTPUT_FILE}")
    print(f"[ingest] manifest: {path}")


if __name__ == "__main__":
    main()
