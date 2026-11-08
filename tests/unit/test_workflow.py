"""
Tests for the M3.6 Vertex AI pipeline definition (src/workflow/pipeline.py).

Scope: what can go wrong before anything reaches GCP -- the wrong image or order, a
parameter that never reaches the stage as an env var, a run that writes over
processed/v1/, and a gate that passes a bad model.
Run: uv run pytest tests/unit/test_workflow.py -q
"""

import json
import os
import stat
import subprocess
import sys
from datetime import UTC, datetime
from types import SimpleNamespace

import pytest
import yaml

from shared.config import processed_version
from workflow import pipeline as wf


@pytest.fixture(scope="module")
def spec(tmp_path_factory):
    path = tmp_path_factory.mktemp("spec") / "p.yaml"
    wf.compile_pipeline(str(path), image_tag="abc1234", git_commit="abc1234")
    return yaml.safe_load(path.read_text())


def _executor(spec, task):
    return spec["deploymentSpec"]["executors"][f"exec-{task}"]["container"]


def _env(container):
    return {e["name"]: e["value"] for e in container.get("env", [])}


# ---- 1. the compiled pipeline ---------------------------------------------------
def test_runs_preprocess_then_training_then_the_gate(spec):
    tasks = spec["root"]["dag"]["tasks"]
    assert set(tasks) == {"preprocess", "train-scorer", "evaluate"}
    assert tasks["train-scorer"]["dependentTasks"] == ["preprocess"]
    assert tasks["evaluate"]["dependentTasks"] == ["train-scorer"]


def test_stages_use_the_tagged_images(spec):
    assert _executor(spec, "preprocess")["image"] == f"{wf.REGISTRY}/preprocess:abc1234"
    assert _executor(spec, "train-scorer")["image"] == f"{wf.REGISTRY}/scorer:abc1234"


def test_stages_read_and_write_gcs_and_only_training_gets_the_wandb_secret(spec):
    pre, train = _env(_executor(spec, "preprocess")), _env(_executor(spec, "train-scorer"))
    for env in (pre, train):
        assert env["STORAGE_MODE"] == "gcs" and env["GCS_BUCKET"] == wf.BUCKET
        assert env["GIT_COMMIT"] == "abc1234"
    assert train["WANDB_API_KEY_SECRET"] == "wandb-api-key"
    assert "WANDB_API_KEY_SECRET" not in pre
    # the key itself never appears in the spec
    assert "WANDB_API_KEY" not in pre and "WANDB_API_KEY" not in train


def test_training_gets_the_custom_job_machine_size(spec):
    res = _executor(spec, "train-scorer")["resources"]
    assert res["resourceCpuLimit"] == "4" and res["resourceMemoryLimit"] == "15G"


def test_no_step_is_cached(spec):
    tasks = spec["root"]["dag"]["tasks"].values()
    assert all(not t.get("cachingOptions", {}).get("enableCache", False) for t in tasks)


def test_defaults_train_on_v1_with_a_floor(spec):
    params = spec["root"]["inputDefinitions"]["parameters"]
    assert params["data_version"]["defaultValue"] == "v1"
    assert params["min_rand_pair"]["defaultValue"] > 0.5
    assert params["min_wc_pair"]["defaultValue"] >= 0.5


# ---- 2. parameters reach the stage as env vars ------------------------------------
def test_stage_command_maps_parameters_onto_env_vars(tmp_path):
    """Run the real shell line with a fake `uv` that prints what the stage would see."""
    fake = tmp_path / "uv"
    fake.write_text('#!/bin/sh\necho "$DATA_VERSION|$PROCESSED_VERSION|$SCORER_VERSION|'
                    '$SAMPLE_N|$*"\n')
    fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
    cmd = wf._stage_command("preprocess.py") + ["sample", "pipeline-x", ""]
    env = {**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}"}
    out = subprocess.run(cmd, env=env, check=True, capture_output=True, text=True).stdout
    assert out.strip() == ("sample|pipeline-x|pipeline-x||"
                           "run --frozen --no-dev python preprocess.py")


def test_processed_version_keeps_pipeline_runs_off_v1(monkeypatch):
    monkeypatch.delenv("PROCESSED_VERSION", raising=False)
    assert processed_version("v1") == "v1"
    monkeypatch.setenv("PROCESSED_VERSION", " pipeline-x ")
    assert processed_version("v1") == "pipeline-x"


def test_run_params_give_each_run_its_own_directory():
    now = datetime(2026, 11, 7, 3, 4, 5, tzinfo=UTC)
    full, sample = wf.run_params(False, now), wf.run_params(True, now)
    assert full == {"data_version": "v1", "run_tag": "pipeline-20261107-030405",
                    "sample_n": ""}
    assert sample["data_version"] == "sample" and sample["sample_n"] == "500"
    assert sample["run_tag"] == "pipeline-sample-20261107-030405"
    assert sample["min_rand_pair"] == 0 and sample["min_wc_pair"] == 0
    assert "v1" not in (full["run_tag"], sample["run_tag"])


# ---- 3. the evaluate gate ---------------------------------------------------------
class _Metrics:
    def __init__(self):
        self.logged = {}

    def log_metric(self, name, value):
        self.logged[name] = value


def _gate(monkeypatch, test_scores, floors=(0.55, 0.5)):
    metrics_json = {"selected": {"key": "tfidf_minilm|no_caption|creator_resid"},
                    "results": {"tfidf_minilm|no_caption|creator_resid": {"composite": {
                        "val": {"rand_pair": 0.62, "wc_pair": 0.52},
                        "test": test_scores}}}}
    opened = []

    class FakeFS:
        def open(self, path):
            opened.append(path)
            from io import StringIO
            return StringIO(json.dumps(metrics_json))

    monkeypatch.setitem(sys.modules, "gcsfs", SimpleNamespace(GCSFileSystem=FakeFS))
    m = _Metrics()
    out = wf.evaluate.python_func(bucket="b", run_tag="pipeline-x", min_rand_pair=floors[0],
                                  min_wc_pair=floors[1], metrics=m)
    return out, m.logged, opened


def test_gate_passes_a_good_model_and_shows_its_metrics(monkeypatch):
    key, logged, opened = _gate(monkeypatch, {"rand_pair": 0.61, "wc_pair": 0.60})
    assert key == "tfidf_minilm|no_caption|creator_resid"
    assert opened == ["b/scorer/pipeline-x/metrics.json"]
    assert logged == {"val_rand_pair": 0.62, "val_wc_pair": 0.52,
                      "test_rand_pair": 0.61, "test_wc_pair": 0.60}


@pytest.mark.parametrize("scores, failing", [
    ({"rand_pair": 0.52, "wc_pair": 0.60}, "rand_pair"),
    ({"rand_pair": 0.61, "wc_pair": 0.49}, "wc_pair"),
    ({"rand_pair": 0.61, "wc_pair": None}, "wc_pair"),
])
def test_gate_fails_below_the_floor(monkeypatch, scores, failing):
    with pytest.raises(ValueError, match=f"test {failing}"):
        _gate(monkeypatch, scores)


def test_a_zero_floor_never_fails(monkeypatch):
    key, logged, _ = _gate(monkeypatch, {"rand_pair": 0.4, "wc_pair": None}, floors=(0, 0))
    assert key and "test_wc_pair" not in logged
