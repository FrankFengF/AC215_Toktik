# brief_builder (M2.7)
# build context is src/, config is mounted at /app/config (see docker-compose.yml)
FROM python:3.11-slim

COPY --from=ghcr.io/astral-sh/uv:0.12.12 /uv /uvx /bin/

WORKDIR /app

# install deps first so this layer is cached
COPY brief_builder/pyproject.toml brief_builder/uv.lock ./
RUN uv sync --frozen --no-dev

COPY shared/ ./shared/
# Files are listed one by one so a local .venv in src/brief_builder/ is never copied.
COPY brief_builder/__init__.py brief_builder/prompts.py brief_builder/scripts.py \
     brief_builder/sampling.py brief_builder/generators.py brief_builder/build_briefs.py \
     ./brief_builder/

ENV DATA_ROOT=/app/data \
    CONFIG_PATH=/app/config/pipeline.yaml \
    BRIEF_BUILDER_MODE=mock

# Default = mock (no credentials, no cost). The real run needs ADC and costs money:
#   make briefs            (BRIEF_BUILDER_MODE=gemini)
ENTRYPOINT ["uv", "run", "--frozen", "--no-dev", "python", "brief_builder/build_briefs.py"]
