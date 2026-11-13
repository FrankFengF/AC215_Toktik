# brief_builder on a cluster GPU

`BRIEF_BUILDER_MODE=local` runs the same prompt and the same response schema as the Gemini
path, against an open-weight model behind an OpenAI-compatible endpoint. On the cluster
that endpoint is vLLM, started by `run_briefs.sbatch` on the job's own GPU. Why there is a
local path at all: docs/decisions.md 2026-11-03.

The default model is `Qwen/Qwen3-14B` (~28 GB of weights, bf16), so it needs a 40 GB or
80 GB GPU. On a smaller GPU, set `LOCAL_LLM_MODEL=Qwen/Qwen3-8B`.

## Where `briefs/v1` was generated: Harvard FASRC (Cannon)

5,665 of the 5,890 briefs in `briefs/v1` were written by this job on the **Harvard FASRC
Cannon cluster**, 2026-11-03 to 2026-11-04. The other 225 come from Gemini on Vertex AI,
written before the project was restricted.

| | |
|---|---|
| Why not Gemini | Vertex AI Gemini access for the project was restricted twice (2026-10-23 and 2026-11-03), most likely because of caption content, the second time after only 20 sequential requests at one per second. A second GCP project or account to get around it was ruled out. The TF agreed to Harvard HPC for the briefs. |
| Cluster | FASRC Cannon, Slurm. Jobs submitted from a login node |
| Partition and GPU | `gpu`, one full NVIDIA A100-SXM4 80 GB (`--gres=gpu:1`, 8 CPUs, 64 GB RAM) |
| Model | `Qwen/Qwen3-14B`, bf16, served by vLLM on the same node, thinking disabled |
| Throughput | 5,665 briefs in ~80 min, about 70 videos per minute at `local_concurrency: 16` |
| Cost | none to the project (cluster allocation); no GCP spend |
| Data in | `data/processed/v1/` and the 225 Gemini rows of `data/briefs/v1/briefs.jsonl`, copied to the cluster as one tarball |
| Data out | `data/briefs/v1/` copied back and tracked by DVC (`data/briefs/v1.dvc`, remote `gs://scriptcue-ac215/dvc`) |
| Provenance | every row records `gen.mode` (`local` / `gemini`) and `gen.model`, so the two sources can always be told apart |

The run's text never left Harvard's cluster: the model runs on the job's own GPU, so no
caption or transcript was sent to a cloud service. The content filter
(`shared/content_filter.py`, added 2026-11-11, after this run) now screens every mode,
`local` included, before the generator sees a video; 128 of the 5,890 rows in `briefs/v1`
would be skipped by it, so the next run writes a new data version (`DATA_VERSION=v2`)
rather than resuming v1 (docs/decisions.md 2026-11-11).

What went wrong on the way, and what fixed it:

- **`gpu_test` is too small for a 14B model.** That partition handed out a MIG slice of an
  A100 (~20 GB) and vLLM ran out of memory loading Qwen3-14B. Use `-p gpu`, which gives a
  full A100 (40 or 80 GB), and accept a longer queue.
- **Hugging Face download stuck at 0 %.** Set `HF_HUB_DISABLE_XET=1` for the download.
- **`FileNotFoundError: 'ninja'` from vLLM.** FlashInfer's sampler compiles on first use and
  the GPU nodes have no `ninja` / `nvcc`. The job sets `VLLM_USE_FLASHINFER_SAMPLER=0`.
- **The model copied the whole transcript into every segment** on the first 20 videos
  (precision ~0.17). Those rows were deleted; the local path now asks the model where each
  segment starts and cuts the transcript in code (docs/decisions.md 2026-11-04).
- **Storage.** The weights are ~30 GB: put `HF_HOME` on lab or scratch storage, not in home,
  and set `HF_HUB_OFFLINE=1` in the job once the model is downloaded.

## One-time setup (login node)

```bash
git clone git@github.com:FrankFengF/AC215_Toktik.git scriptcue && cd scriptcue
curl -LsSf https://astral.sh/uv/install.sh | sh            # if `uv` is missing
uv sync --frozen --project src/brief_builder                # the stage's own env
uv venv ~/envs/vllm --python 3.11 && uv pip install --python ~/envs/vllm vllm
export HF_HOME=/path/on/lab/or/scratch/hf                   # the model is ~30 GB
HF_HUB_DISABLE_XET=1 ~/envs/vllm/bin/hf download Qwen/Qwen3-14B   # once, before the job
```

## Data

The job reads `data/processed/v1/` (the whole folder, the manifest included) and
continues `data/briefs/v1/briefs.jsonl`. Copy both from wherever the last run left them,
for example as one tarball:

```bash
# on a machine with the data (after `dvc pull`)
tar czf briefs_data.tgz data/processed/v1 data/briefs/v1
scp briefs_data.tgz <user>@login.rc.fas.harvard.edu:~/scriptcue/
# on the cluster
cd ~/scriptcue && tar xzf briefs_data.tgz
```

```
data/processed/v1/modeling.parquet, manifest.json, ...
data/briefs/v1/briefs.jsonl           # the briefs already written are skipped
```

## Run

```bash
export HF_HOME=/path/on/lab/or/scratch/hf HF_HUB_OFFLINE=1
mkdir -p logs                     # Slurm opens logs/briefs_<job>.out before the job starts
ARGS="--limit 20" sbatch -p gpu -t 00:30:00 src/brief_builder/cluster/run_briefs.sbatch   # check first
cat data/briefs/v1/stats.json
sbatch -p gpu -t 12:00:00 src/brief_builder/cluster/run_briefs.sbatch                     # the rest
squeue -u $USER                   # queue state; `sacct -j <job> --format=JobID,Elapsed,State` after
```

`logs/briefs_<job>.out` has the stage's output and `logs/vllm_<job>.log` the server's.
`local_concurrency` (config, default 16) is how many requests the stage keeps in flight.
vLLM batches them, so this is where the speed comes from. Use 1–2 for Ollama on a laptop.

The run is resumable: a job killed by its time limit keeps every brief it wrote, and
resubmitting continues from there.

## Bringing the results back

Copy `data/briefs/v1/` back to a machine with the repo and DVC credentials, then:

```bash
dvc add data/briefs/v1 && dvc push       # data to gs://scriptcue-ac215/dvc
git add data/briefs/v1.dvc && git commit  # the pointer to git
```

## Laptop or Colab instead

Any OpenAI-compatible server works. With Ollama:

```bash
ollama pull qwen3:8b
BRIEF_BUILDER_MODE=local LOCAL_LLM_URL=http://localhost:11434/v1 LOCAL_LLM_MODEL=qwen3:8b \
    uv run --project src/brief_builder python src/brief_builder/build_briefs.py --limit 20
```
