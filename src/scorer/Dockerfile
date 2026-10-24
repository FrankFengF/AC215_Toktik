# scorer (M2.9)
# build context is src/, config is mounted at /app/config (see docker-compose.yml)
FROM python:3.11-slim

COPY --from=ghcr.io/astral-sh/uv:0.12.12 /uv /uvx /bin/

WORKDIR /app

# install deps first so this layer is cached
COPY scorer/pyproject.toml scorer/uv.lock ./
RUN uv sync --frozen --no-dev

COPY shared/ ./shared/
# Keep the code inside a `scorer/` package (not flat in /app): model.joblib
# pickles PercentileNormalizer as `scorer.normalize.PercentileNormalizer`, and
# api_service / evaluator can only unpickle it if that import path exists.
# Files are listed one by one so a local .venv in src/scorer/ is never copied.
COPY scorer/__init__.py scorer/normalize.py scorer/train_scorer.py scorer/score.py \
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
