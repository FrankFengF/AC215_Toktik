"""
config.py - load config/pipeline.yaml

Purpose: one place to read the yaml config and the DATA_VERSION / PROCESSED_VERSION /
         SAMPLE_N env vars.
Inputs:  CONFIG_PATH env var (default config/pipeline.yaml)
Outputs: dict
Run:     not a script, use `from shared.config import load_config`
"""

import os

import yaml


def load_config(path=None):
    path = path or os.getenv("CONFIG_PATH", "config/pipeline.yaml")
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def data_version(cfg):
    # env var overrides the yaml
    return os.getenv("DATA_VERSION", "").strip() or str(cfg["data_version"])


def sample_n():
    # SAMPLE_N empty -> None (use all rows)
    raw = os.getenv("SAMPLE_N", "").strip()
    return int(raw) if raw else None


def processed_version(version):
    # processed/<version>/ by default. A pipeline run sets PROCESSED_VERSION so preprocess
    # writes, and the scorer reads, its own directory instead of the shared processed/v1/.
    return os.getenv("PROCESSED_VERSION", "").strip() or version
