# api_service (M2.13)
# build context is src/, config is mounted at /app/config (see docker-compose.yml)
FROM python:3.11-slim

COPY --from=ghcr.io/astral-sh/uv:0.12.12 /uv /uvx /bin/

WORKDIR /app

# install deps first so this layer is cached
COPY api_service/pyproject.toml api_service/uv.lock ./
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
# The scorer's inference code, as the `scorer` package: model.joblib unpickles
# `scorer.normalize.PercentileNormalizer`, so that import path must exist;
# embed.py runs the frozen MiniLM encoder of the final scorer model.
COPY scorer/__init__.py scorer/normalize.py scorer/embed.py scorer/score.py ./scorer/
COPY api_service/__init__.py api_service/main.py api_service/model_client.py api_service/prompt.py api_service/rate_limit.py api_service/request_log.py api_service/scoring.py ./api_service/

ENV DATA_ROOT=/app/data \
    CONFIG_PATH=/app/config/pipeline.yaml

EXPOSE 9000
ENTRYPOINT ["uv", "run", "--frozen", "--no-dev", "uvicorn", "api_service.main:app", "--host", "0.0.0.0", "--port", "9000", "--no-access-log"]
