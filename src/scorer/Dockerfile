# scorer (M2.9)
# build context is src/, config is mounted at /app/config (see docker-compose.yml)
FROM python:3.11-slim

COPY --from=ghcr.io/astral-sh/uv:0.12.12 /uv /uvx /bin/

WORKDIR /app

# install deps first so this layer is cached
COPY scorer/pyproject.toml scorer/uv.lock ./
RUN uv sync --frozen --no-dev

# Pre-download the pinned MiniLM encoder (scorer.encoder in config/pipeline.yaml) so
# the container embeds without network access. Keep MINILM_REVISION in sync with it.
ARG MINILM=sentence-transformers/all-MiniLM-L6-v2
ARG MINILM_REVISION=1110a243fdf4706b3f48f1d95db1a4f5529b4d41
ENV HF_HOME=/opt/hf
RUN uv run --frozen --no-dev python -c "from huggingface_hub import snapshot_download; \
snapshot_download('${MINILM}', revision='${MINILM_REVISION}', \
allow_patterns=['config.json', 'model.safetensors', 'tokenizer*', 'vocab.txt', 'special_tokens_map.json'])"

COPY shared/ ./shared/
# Keep the code inside a `scorer/` package (not flat in /app): model.joblib
# pickles PercentileNormalizer as `scorer.normalize.PercentileNormalizer`, and
# api_service / evaluator can only unpickle it if that import path exists.
# Files are listed one by one so a local .venv in src/scorer/ is never copied.
COPY scorer/__init__.py scorer/normalize.py scorer/embed.py scorer/composite.py \
     scorer/tracking.py scorer/train_scorer.py scorer/score.py \
     scorer/permutation_test.py scorer/reward_probe.py ./scorer/

ENV DATA_ROOT=/app/data \
    CONFIG_PATH=/app/config/pipeline.yaml

# Default = train. Inference:
#   docker compose run --rm --entrypoint "uv run --frozen --no-dev python scorer/score.py" scorer --demo
# Permutation test (after training; reads scorer/<version>/metrics.json):
#   make scorer-permutation
# What the scorer may be used for (reward / ranker / label signal):
#   make scorer-reward-probe
ENTRYPOINT ["uv", "run", "--frozen", "--no-dev", "python", "scorer/train_scorer.py"]
