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


def test_defaults_train_on_v1_with_the_config_gate(spec):
    params = spec["root"]["inputDefinitions"]["parameters"]
    g = wf.gate_params()
    assert params["data_version"]["defaultValue"] == "v1"
    assert params["min_rand_pair"]["defaultValue"] == g["min_rand_pair"] > 0.5
    assert params["min_wc_pair"]["defaultValue"] == g["min_wc_pair"] >= 0.5
    assert params["max_rand_pair_drop"]["defaultValue"] == g["max_rand_pair_drop"] >= 0
    assert params["baseline_version"]["defaultValue"] == g["baseline_version"]


def test_gate_params_come_from_the_config_and_compare_with_the_served_scorer(tmp_path):
    cfg = tmp_path / "pipeline.yaml"
    cfg.write_text("retrain: {min_rand_pair: 0.6, min_wc_pair: 0.51, max_rand_pair_drop: 0.01}\n"
                   "serving: {scorer_version: v9}\n")
    assert wf.gate_params(cfg) == {"min_rand_pair": 0.6, "min_wc_pair": 0.51,
                                   "max_rand_pair_drop": 0.01, "baseline_version": "v9"}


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
    assert sample["max_rand_pair_drop"] < 0
    assert "v1" not in (full["run_tag"], sample["run_tag"])


def test_run_tag_is_handed_to_github_actions(tmp_path, monkeypatch):
    out = tmp_path / "out"
    monkeypatch.setenv("GITHUB_OUTPUT", str(out))
    wf.write_github_output({"run_tag": "pipeline-x"})
    assert out.read_text() == "run_tag=pipeline-x\n"
    monkeypatch.delenv("GITHUB_OUTPUT")
    wf.write_github_output({"run_tag": "pipeline-y"})  # outside Actions: no file, no error
    assert out.read_text() == "run_tag=pipeline-x\n"


# ---- 3. the evaluate gate ---------------------------------------------------------
class _Metrics:
    def __init__(self):
        self.logged = {}

    def log_metric(self, name, value):
        self.logged[name] = value


KEY = "tfidf_minilm|no_caption|creator_resid"


def _metrics_json(test_scores):
    return {"selected": {"key": KEY},
            "results": {KEY: {"composite": {"val": {"rand_pair": 0.62, "wc_pair": 0.52},
                                            "test": test_scores}}}}


def _gate(monkeypatch, test_scores, floors=(0.55, 0.5), max_drop=-1.0, baseline="",
          baseline_scores=None):
    files = {"b/scorer/pipeline-x/metrics.json": _metrics_json(test_scores)}
    if baseline:
        files[f"b/scorer/{baseline}/metrics.json"] = _metrics_json(baseline_scores)
    opened = []

    class FakeFS:
        def open(self, path):
            opened.append(path)
            from io import StringIO
            return StringIO(json.dumps(files[path]))

    monkeypatch.setitem(sys.modules, "gcsfs", SimpleNamespace(GCSFileSystem=FakeFS))
    m = _Metrics()
    out = wf.evaluate.python_func(bucket="b", run_tag="pipeline-x", min_rand_pair=floors[0],
                                  min_wc_pair=floors[1], max_rand_pair_drop=max_drop,
                                  baseline_version=baseline, metrics=m)
    return out, m.logged, opened


def test_gate_passes_a_good_model_and_shows_its_metrics(monkeypatch):
    key, logged, opened = _gate(monkeypatch, {"rand_pair": 0.61, "wc_pair": 0.60})
    assert key == KEY
    assert opened == ["b/scorer/pipeline-x/metrics.json"]
    assert logged == {"val_rand_pair": 0.62, "val_wc_pair": 0.52,
                      "test_rand_pair": 0.61, "test_wc_pair": 0.60}


def test_gate_compares_with_the_served_scorer(monkeypatch):
    _, logged, opened = _gate(monkeypatch, {"rand_pair": 0.595, "wc_pair": 0.60},
                              max_drop=0.02, baseline="v1-vertex",
                              baseline_scores={"rand_pair": 0.612, "wc_pair": 0.60})
    assert opened[-1] == "b/scorer/v1-vertex/metrics.json"
    assert logged["baseline_test_rand_pair"] == 0.612


def test_gate_fails_a_regression_against_the_served_scorer(monkeypatch):
    # above the absolute floor, but more than 0.02 below v1-vertex
    with pytest.raises(ValueError, match=r"test rand_pair 0.58 < 0.592 \(v1-vertex"):
        _gate(monkeypatch, {"rand_pair": 0.58, "wc_pair": 0.60}, max_drop=0.02,
              baseline="v1-vertex", baseline_scores={"rand_pair": 0.612, "wc_pair": 0.60})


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


# ---- 4. the retrain workflow (M5.5) -----------------------------------------------
@pytest.fixture(scope="module")
def retrain():
    path = wf.CONFIG_PATH.parents[1] / ".github" / "workflows" / "retrain.yml"
    doc = yaml.safe_load(path.read_text())
    steps = doc["jobs"]["retrain"]["steps"]
    return doc, {s.get("name"): s for s in steps}, steps


def test_retrain_runs_on_new_data_and_code_changes(retrain):
    on = retrain[0][True]  # yaml reads the bare key `on` as True
    paths = on["push"]["paths"]
    assert on["push"]["branches"] == ["main"]
    for p in ("data/raw/*.dvc", "src/preprocess/**", "src/scorer/**", "src/shared/**",
              "src/workflow/**", "config/pipeline.yaml"):
        assert p in paths
    assert "workflow_dispatch" in on


def test_retrain_deploys_only_after_the_gate_and_never_a_sample(retrain):
    _, by_name, steps = retrain
    names = [s.get("name") for s in steps]
    run = next(s for s in steps if s.get("id") == "pipeline")
    promote = by_name["Promote the scorer to scorer/production/"]
    deploy = by_name["Deploy the new scorer to the API on Cloud Run"]
    gke = by_name["Deploy the new scorer to the API on GKE"]
    assert "pipeline.py run" in run["run"] and "--wait" in run["run"]
    # a failed gate fails the pipeline step, so the later steps never run
    assert names.index(run["name"]) < names.index(promote["name"]) < names.index(deploy["name"])
    assert names.index(deploy["name"]) < names.index(gke["name"])
    for step in (promote, deploy, gke):
        assert "always()" not in step["if"] and step["if"] == "env.SAMPLE != 'true'"
    assert '"$SCORERS/production"' in promote["run"] and "PROMOTED_FROM" in promote["run"]
    assert "SCORER_VERSION=production" in deploy["run"]
    assert "rollout restart deployment/api-service" in gke["run"]
    # each target is skipped, not failed, when it does not exist (before / after M5.2)
    assert "exit 0" in deploy["run"] and "exit 0" in gke["run"]
    # a cluster without the API deployment yet is skipped too
    assert gke["run"].index("get deployment/api-service") < gke["run"].index("rollout restart")


def test_the_api_serves_the_promoted_scorer():
    cfg = yaml.safe_load(wf.CONFIG_PATH.read_text())
    assert cfg["serving"]["scorer_version"] == "production"
    assert wf.gate_params()["baseline_version"] == "production"
