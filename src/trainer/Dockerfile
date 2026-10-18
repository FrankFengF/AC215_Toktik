# trainer (M2.10 zero-shot baseline now; SFT / DPO in MS3)
# build context is src/, config is mounted at /app/config (see docker-compose.yml)
FROM python:3.11-slim

COPY --from=ghcr.io/astral-sh/uv:0.12.12 /uv /uvx /bin/

WORKDIR /app

# install deps first so this layer is cached (CPU-only torch, see pyproject.toml)
COPY trainer/pyproject.toml trainer/uv.lock ./
RUN uv sync --frozen --no-dev

COPY shared/ ./shared/
# The scorer is unpickled here, so its package must exist at /app/scorer/
# (model.joblib refers to scorer.normalize.PercentileNormalizer).
COPY scorer/__init__.py scorer/normalize.py scorer/train_scorer.py scorer/score.py ./scorer/
COPY trainer/__init__.py trainer/baseline_generate.py ./trainer/

# HF_HOME is a named volume in docker-compose.yml, so the ~4.5 GB of weights
# are downloaded once, not on every run.
ENV DATA_ROOT=/app/data \
    CONFIG_PATH=/app/config/pipeline.yaml \
    HF_HOME=/app/.cache/huggingface

ENTRYPOINT ["uv", "run", "--frozen", "--no-dev", "python", "trainer/baseline_generate.py"]
