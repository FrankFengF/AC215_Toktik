# brief_builder on a cluster GPU

`BRIEF_BUILDER_MODE=local` runs the same prompt and the same response schema as the Gemini
path, against an open-weight model behind an OpenAI-compatible endpoint. On the cluster
that endpoint is vLLM, started by `run_briefs.sbatch` on the job's own GPU. Why there is a
local path at all: docs/decisions.md 2026-11-03.

The default model is `Qwen/Qwen3-14B` (~28 GB of weights, bf16), so it needs a 40 GB or
80 GB GPU. On a smaller GPU, set `LOCAL_LLM_MODEL=Qwen/Qwen3-8B`.

## One-time setup (login node)

```bash
git clone git@github.com:FrankFengF/AC215_Toktik.git scriptcue && cd scriptcue
git checkout feat/M3-brief-builder-resume
curl -LsSf https://astral.sh/uv/install.sh | sh            # if `uv` is missing
uv sync --frozen --project src/brief_builder                # the stage's own env
uv venv ~/envs/vllm --python 3.11 && uv pip install --python ~/envs/vllm vllm
export HF_HOME=/path/on/scratch/hf                          # the model is ~28 GB
~/envs/vllm/bin/huggingface-cli download Qwen/Qwen3-14B     # once, before the job
```

## Data

The job reads `data/processed/v1/` (the whole folder, the manifest included) and
continues `data/briefs/v1/briefs.jsonl`. Copy both from wherever the last run left them:

```
data/processed/v1/modeling.parquet, manifest.json, ...
data/briefs/v1/briefs.jsonl           # the briefs already written are skipped
```

## Run

```bash
export HF_HOME=/path/on/scratch/hf
mkdir -p logs                     # Slurm opens logs/briefs_<job>.out before the job starts
ARGS="--limit 20" sbatch src/brief_builder/cluster/run_briefs.sbatch   # check first
cat data/briefs/v1/stats.json
sbatch src/brief_builder/cluster/run_briefs.sbatch                     # the rest
```

`logs/briefs_<job>.out` has the stage's output and `logs/vllm_<job>.log` the server's.
`local_concurrency` (config, default 16) is how many requests the stage keeps in flight.
vLLM batches them, so this is where the speed comes from. Use 1–2 for Ollama on a laptop.

## Laptop or Colab instead

Any OpenAI-compatible server works. With Ollama:

```bash
ollama pull qwen3:8b
BRIEF_BUILDER_MODE=local LOCAL_LLM_URL=http://localhost:11434/v1 LOCAL_LLM_MODEL=qwen3:8b \
    uv run --project src/brief_builder python src/brief_builder/build_briefs.py --limit 20
```
