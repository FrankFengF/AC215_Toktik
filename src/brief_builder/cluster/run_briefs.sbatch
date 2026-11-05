#!/bin/bash
# run_briefs.sbatch -- brief_builder with a local open model on one cluster GPU.
#
# Starts a vLLM OpenAI-compatible server on the node, waits for it, runs
# build_briefs.py in BRIEF_BUILDER_MODE=local against it, then stops the server.
# Resumable like every brief_builder run: briefs already in data/briefs/v1 are kept.
#
# One-time setup and how to submit: src/brief_builder/cluster/README.md
#   sbatch src/brief_builder/cluster/run_briefs.sbatch                    # everything left
#   ARGS="--limit 20" sbatch src/brief_builder/cluster/run_briefs.sbatch  # a quick check
#
# Partition names differ between clusters: adjust -p if `gpu` is not yours.
#SBATCH -J briefs
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 04:00:00
#SBATCH -o logs/briefs_%j.out

set -euo pipefail

MODEL="${LOCAL_LLM_MODEL:-Qwen/Qwen3-14B}"
PORT="${PORT:-8000}"
VLLM_ENV="${VLLM_ENV:-$HOME/envs/vllm}"
export HF_HOME="${HF_HOME:?set HF_HOME to a folder with room for the model, e.g. on scratch}"
# FlashInfer's sampler JIT-compiles on first use and needs ninja + nvcc, which
# cluster GPU nodes usually lack ("No such file or directory: 'ninja'").
# PyTorch's sampler needs nothing and gives the same distribution.
export VLLM_USE_FLASHINFER_SAMPLER="${VLLM_USE_FLASHINFER_SAMPLER:-0}"

cd "${SLURM_SUBMIT_DIR:-.}"
mkdir -p logs
nvidia-smi --query-gpu=name,memory.total --format=csv

# ---- 1. the model server ----
"$VLLM_ENV/bin/vllm" serve "$MODEL" --port "$PORT" --max-model-len 8192 \
    --gpu-memory-utilization 0.90 > "logs/vllm_${SLURM_JOB_ID:-local}.log" 2>&1 &
SERVER=$!
trap 'kill $SERVER 2>/dev/null || true' EXIT

for _ in $(seq 1 120); do                       # loading a 14B model takes a few minutes
    curl -sf "http://localhost:$PORT/v1/models" >/dev/null && break
    kill -0 $SERVER 2>/dev/null || { echo "vLLM exited, see logs/vllm_*.log"; exit 1; }
    sleep 10
done
curl -sf "http://localhost:$PORT/v1/models" >/dev/null || { echo "vLLM never came up"; exit 1; }

# ---- 2. the stage ----
BRIEF_BUILDER_MODE=local LOCAL_LLM_URL="http://localhost:$PORT/v1" LOCAL_LLM_MODEL="$MODEL" \
    uv run --frozen --project src/brief_builder python src/brief_builder/build_briefs.py ${ARGS:-}
