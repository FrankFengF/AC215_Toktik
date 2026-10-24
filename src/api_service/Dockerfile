# api_service (M2.13)
# build context is src/, config is mounted at /app/config (see docker-compose.yml)
FROM python:3.11-slim

COPY --from=ghcr.io/astral-sh/uv:0.12.12 /uv /uvx /bin/

WORKDIR /app

# install deps first so this layer is cached
COPY api_service/pyproject.toml api_service/uv.lock ./
RUN uv sync --frozen --no-dev

COPY shared/ ./shared/
# The scorer's inference code, as the `scorer` package: model.joblib unpickles
# `scorer.normalize.PercentileNormalizer`, so that import path must exist.
COPY scorer/__init__.py scorer/normalize.py scorer/score.py ./scorer/
COPY api_service/__init__.py api_service/main.py api_service/model_client.py api_service/prompt.py api_service/scoring.py ./api_service/

ENV DATA_ROOT=/app/data \
    CONFIG_PATH=/app/config/pipeline.yaml

EXPOSE 9000
ENTRYPOINT ["uv", "run", "--frozen", "--no-dev", "uvicorn", "api_service.main:app", "--host", "0.0.0.0", "--port", "9000"]
