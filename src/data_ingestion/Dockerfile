# data_ingestion (M2.5)
# build context is src/, config is mounted at /app/config (see docker-compose.yml)
FROM python:3.11-slim

COPY --from=ghcr.io/astral-sh/uv:0.12.12 /uv /uvx /bin/

WORKDIR /app

# install deps first so this layer is cached
COPY data_ingestion/pyproject.toml data_ingestion/uv.lock ./
RUN uv sync --frozen --no-dev

COPY shared/ ./shared/
COPY data_ingestion/ingest.py ./

ENV DATA_ROOT=/app/data \
    CONFIG_PATH=/app/config/pipeline.yaml

ENTRYPOINT ["uv", "run", "--frozen", "--no-dev", "python", "ingest.py"]
