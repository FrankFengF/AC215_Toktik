"""
pipeline.py - M3.6 Vertex AI pipeline: preprocess -> train scorer -> evaluate gate

Purpose: run the cheap data stage and the scorer training as one Vertex AI Pipelines
         (KFP v2) job, with a gate that fails the run when the trained model scores
         below a floor. Each stage runs its existing image unchanged; the pipeline only
         wires them together through GCS.
Inputs:  raw/<data_version>/metadata.parquet in gs://<bucket>/ (already versioned by DVC),
         the stage images in Artifact Registry (README "Vertex AI pipeline"),
         the gate thresholds in config/pipeline.yaml retrain: (M5.5, docs/retrain.md)
Outputs: processed/<run_tag>/ and scorer/<run_tag>/ in the bucket, never processed/v1/ or
         scorer/v1/; a W&B run from the training step; gate metrics in the Vertex UI
Run:     uv run --project src/workflow python src/workflow/pipeline.py compile
         uv run --project src/workflow python src/workflow/pipeline.py run --sample
         uv run --project src/workflow python src/workflow/pipeline.py run
         (or make vertex-pipeline-sample / make vertex-pipeline)

.github/workflows/retrain.yml runs the same `run --wait` from GitHub Actions when the data
pointers or the training code change on main (M5.5).

This is one way to run training, not the only one: `make pipeline` (local Docker) and the
custom job in config/vertex_scorer.yaml still work on their own (docs/status.md M3.6).
"""

import argparse
import os
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import yaml
from kfp import compiler, dsl
from kfp.dsl import Metrics, Output

PROJECT = "scriptcue-ac215"
REGION = "us-central1"
BUCKET = "scriptcue-ac215"
REGISTRY = f"{REGION}-docker.pkg.dev/{PROJECT}/scriptcue"
SERVICE_ACCOUNT = f"scriptcue-pipeline@{PROJECT}.iam.gserviceaccount.com"
PIPELINE_ROOT = f"gs://{BUCKET}/pipeline_root"
PIPELINE_NAME = "scriptcue-scorer-pipeline"
DEFAULT_SPEC = "scorer_pipeline.yaml"

# Stage images are tagged with the short commit they were built from (README).
DEFAULT_IMAGE_TAG = "latest"

CONFIG_PATH = Path(__file__).resolve().parents[2] / "config" / "pipeline.yaml"


def gate_params(path=CONFIG_PATH):
    """Gate thresholds (config retrain:) and the scorer they are compared with."""
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    r = cfg["retrain"]
    return {"min_rand_pair": float(r["min_rand_pair"]),
            "min_wc_pair": float(r["min_wc_pair"]),
            "max_rand_pair_drop": float(r["max_rand_pair_drop"]),
            "baseline_version": str(cfg["serving"]["scorer_version"])}


def _stage_command(script):
    """Run a stage's own entrypoint with pipeline parameters as env vars.

    KFP passes parameters as arguments, while the stages read env vars, so a
    small shell line maps $1..$3 onto them. An empty SAMPLE_N means all rows.
    """
    return ["sh", "-c",
            ('DATA_VERSION="$1" PROCESSED_VERSION="$2" SCORER_VERSION="$2" SAMPLE_N="$3" '
            f'exec uv run --frozen --no-dev python {script}'),
            script]


def build_pipeline(image_tag=DEFAULT_IMAGE_TAG, git_commit="unknown"):
    """Return the pipeline function for one image tag (the images are fixed per run)."""
    preprocess_image = f"{REGISTRY}/preprocess:{image_tag}"
    scorer_image = f"{REGISTRY}/scorer:{image_tag}"
    g = gate_params()

    @dsl.container_component
    def preprocess(data_version: str, run_tag: str, sample_n: str):
        return dsl.ContainerSpec(image=preprocess_image,
                                 command=_stage_command("preprocess.py"),
                                 args=[data_version, run_tag, sample_n])

    @dsl.container_component
    def train_scorer(data_version: str, run_tag: str, sample_n: str):
        return dsl.ContainerSpec(image=scorer_image,
                                 command=_stage_command("scorer/train_scorer.py"),
                                 args=[data_version, run_tag, sample_n])

    @dsl.pipeline(name=PIPELINE_NAME,
                  description="preprocess -> train scorer (W&B) -> evaluate gate")
    def scorer_pipeline(data_version: str = "v1", run_tag: str = "pipeline-manual",
                        sample_n: str = "", min_rand_pair: float = g["min_rand_pair"],
                        min_wc_pair: float = g["min_wc_pair"],
                        max_rand_pair_drop: float = g["max_rand_pair_drop"],
                        baseline_version: str = g["baseline_version"]):
        env = {"STORAGE_MODE": "gcs", "GCS_BUCKET": BUCKET, "GCP_PROJECT": PROJECT,
               "GIT_COMMIT": git_commit}

        pre = preprocess(data_version=data_version, run_tag=run_tag, sample_n=sample_n)
        pre.set_display_name("preprocess")
        pre.set_cpu_limit("2").set_memory_limit("8G")

        train = train_scorer(data_version=data_version, run_tag=run_tag, sample_n=sample_n)
        train.set_display_name("train scorer")
        # Same size as the custom job (n1-standard-4: 4 vCPU, 15 GB).
        train.set_cpu_limit("4").set_memory_limit("15G")
        train.set_env_variable("WANDB_API_KEY_SECRET", "wandb-api-key")
        train.after(pre)

        for task in (pre, train):
            for name, value in env.items():
                task.set_env_variable(name, value)
            # A stage is deterministic in its inputs, but its output lives in GCS, not in
            # KFP's artifact store: a cached step would skip writing a new run_tag dir.
            task.set_caching_options(False)

        gate = evaluate(bucket=BUCKET, run_tag=run_tag, min_rand_pair=min_rand_pair,
                        min_wc_pair=min_wc_pair, max_rand_pair_drop=max_rand_pair_drop,
                        baseline_version=baseline_version)
        gate.set_display_name("evaluate gate")
        gate.set_caching_options(False)
        gate.after(train)

    return scorer_pipeline


@dsl.component(base_image="python:3.11-slim", packages_to_install=["gcsfs>=2024.6"])
def evaluate(bucket: str, run_tag: str, min_rand_pair: float, min_wc_pair: float,
             max_rand_pair_drop: float, baseline_version: str,
             metrics: Output[Metrics]) -> str:
    """Read scorer/<run_tag>/metrics.json, show it in Vertex, fail below the floor.

    Floors apply to the test split of the selected model: rand_pair is the primary
    metric and wc_pair (within creator) the constraint (docs/decisions.md 2026-11-03).
    The no-regression check compares test rand_pair with scorer/<baseline_version>/,
    the scorer the API serves; a negative max_rand_pair_drop or an empty
    baseline_version turns it off.
    """
    import json

    import gcsfs

    fs = gcsfs.GCSFileSystem()

    def test_composite(version):
        with fs.open(f"{bucket}/scorer/{version}/metrics.json") as f:
            m = json.load(f)
        key = m["selected"]["key"]
        return key, m["results"][key]["composite"]

    key, composite = test_composite(run_tag)
    for split in ("val", "test"):
        for name in ("rand_pair", "wc_pair"):
            value = composite[split][name]
            if value is not None:
                metrics.log_metric(f"{split}_{name}", value)

    test = composite["test"]
    problems = [f"test {name} {test[name]} < {floor}"
                for name, floor in (("rand_pair", min_rand_pair), ("wc_pair", min_wc_pair))
                if floor > 0 and (test[name] is None or test[name] < floor)]

    if baseline_version and max_rand_pair_drop >= 0:
        base = test_composite(baseline_version)[1]["test"]["rand_pair"]
        metrics.log_metric("baseline_test_rand_pair", base)
        floor = round(base - max_rand_pair_drop, 4)
        if test["rand_pair"] is None or test["rand_pair"] < floor:
            problems.append(f"test rand_pair {test['rand_pair']} < {floor} "
                            f"({baseline_version} {base} - {max_rand_pair_drop})")
    if problems:
        raise ValueError(f"scorer/{run_tag} failed the gate: " + "; ".join(problems))
    return key


def compile_pipeline(path=DEFAULT_SPEC, image_tag=DEFAULT_IMAGE_TAG, git_commit="unknown"):
    compiler.Compiler().compile(build_pipeline(image_tag, git_commit), package_path=path)
    return path


def short_commit():
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], check=True,
                              capture_output=True, text=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def run_params(sample, now=None):
    """Pipeline parameters: a sample run trains on 500 rows and skips the gate."""
    stamp = (now or datetime.now(UTC)).strftime("%Y%m%d-%H%M%S")
    if sample:
        return {"data_version": "sample", "run_tag": f"pipeline-sample-{stamp}",
                "sample_n": "500", "min_rand_pair": 0.0, "min_wc_pair": 0.0,
                "max_rand_pair_drop": -1.0}
    return {"data_version": "v1", "run_tag": f"pipeline-{stamp}", "sample_n": ""}


def write_github_output(params, path=None):
    """In GitHub Actions, hand the run tag to later steps ($GITHUB_OUTPUT)."""
    path = path or os.getenv("GITHUB_OUTPUT")
    if path:
        with open(path, "a", encoding="utf-8") as f:
            f.write(f"run_tag={params['run_tag']}\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("compile", "run"):
        p = sub.add_parser(name)
        p.add_argument("--image-tag", default=None,
                       help="tag of the preprocess and scorer images (default: short HEAD)")
        p.add_argument("--out", default=DEFAULT_SPEC, help="compiled pipeline spec path")
    run = sub.choices["run"]
    run.add_argument("--sample", action="store_true", help="500-row smoke run, no floor")
    run.add_argument("--wait", action="store_true", help="block until the run finishes")
    args = ap.parse_args()

    tag = args.image_tag or short_commit()
    spec = compile_pipeline(args.out, tag, git_commit=tag)
    print(f"[workflow] compiled {spec} (images :{tag})")
    if args.cmd == "compile":
        return

    from google.cloud import aiplatform  # only needed to submit

    params = run_params(args.sample)
    aiplatform.init(project=PROJECT, location=REGION)
    job = aiplatform.PipelineJob(display_name=f"{PIPELINE_NAME}-{params['run_tag']}",
                                 template_path=spec, pipeline_root=PIPELINE_ROOT,
                                 parameter_values=params, enable_caching=False)
    job.submit(service_account=SERVICE_ACCOUNT)
    write_github_output(params)
    print(f"[workflow] submitted run_tag={params['run_tag']}")
    print(f"[workflow] console: https://console.cloud.google.com/vertex-ai/pipelines/runs"
          f"?project={PROJECT}")
    if args.wait:
        job.wait()


if __name__ == "__main__":
    main()
