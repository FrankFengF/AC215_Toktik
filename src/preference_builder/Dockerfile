# preference_builder (M2.8)
# build context is src/, config is mounted at /app/config (see docker-compose.yml)
FROM python:3.11-slim

COPY --from=ghcr.io/astral-sh/uv:0.12.12 /uv /uvx /bin/

WORKDIR /app

# install deps first so this layer is cached
COPY preference_builder/pyproject.toml preference_builder/uv.lock ./
RUN uv sync --frozen --no-dev

COPY shared/ ./shared/
# Files are listed one by one so a local .venv in src/preference_builder/ is never copied.
COPY preference_builder/__init__.py preference_builder/build_pairs.py ./preference_builder/

ENV DATA_ROOT=/app/data \
    CONFIG_PATH=/app/config/pipeline.yaml \
    PREFS_VERSION=v1

# Reads briefs/<preference_builder.briefs_version>/ and writes prefs/$PREFS_VERSION/ where
# STORAGE_MODE says. No API, no credentials in local mode, no cost. Refuses a mock briefs run.
ENTRYPOINT ["uv", "run", "--frozen", "--no-dev", "python", "preference_builder/build_pairs.py"]
