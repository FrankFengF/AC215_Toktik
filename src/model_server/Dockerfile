# model_server (M3.7) -- the zero-shot generator as a CPU-only Ollama server with the weights inside.
#
# Purpose : Serve one Ollama model (serving.model in config/pipeline.yaml) over HTTP on :8080,
#           for Cloud Run. api_service (MODEL_MODE=remote) calls its /api/chat.
#           Deviation from the python:3.11-slim + uv convention: this image runs no Python
#           code, it is the Ollama server itself (decisions.md 2026-11-09).
# Inputs  : build arg MODEL, an Ollama tag such as qwen3.5:2b (the Makefile reads it from config)
# Outputs : image that answers POST /api/chat and GET /api/tags on port 8080
# Run     : make model-server        (build for this machine and run on http://localhost:8080)
#           make deploy-model        (build for linux/amd64, push, deploy to Cloud Run)
#
# The weights are pulled at BUILD time, so a cold start on Cloud Run downloads nothing.

ARG OLLAMA_VERSION=0.40.15

# ---- 1. Pull the weights on the build machine's own architecture ----
# Model files are plain data (no CPU-specific code), so this stage runs natively even when
# the final image is linux/amd64 and the build runs on an arm64 Mac: no slow emulation.
FROM --platform=$BUILDPLATFORM ollama/ollama:${OLLAMA_VERSION} AS weights
ARG MODEL
ENV OLLAMA_MODELS=/models
# Start a temporary server, wait until it answers, pull the model; the server dies with the stage.
RUN test -n "$MODEL" || (echo "build arg MODEL is required, e.g. qwen3.5:2b" && exit 1); \
    ollama serve > /tmp/serve.log 2>&1 & \
    for i in $(seq 1 30); do ollama list > /dev/null 2>&1 && break; sleep 1; done; \
    ollama pull "$MODEL"

# ---- 2. Ollama without its GPU back ends (target architecture) ----
# CUDA, MLX and Vulkan libraries are ~4.4 GB of the official image; Cloud Run CPU never
# loads them. Deleting them here does not shrink THIS stage (layers only add), which is
# why stage 3 copies the remaining files into a fresh base.
FROM ollama/ollama:${OLLAMA_VERSION} AS ollama
RUN rm -rf /usr/lib/ollama/cuda_* /usr/lib/ollama/mlx_* /usr/lib/ollama/vulkan /usr/lib/ollama/include

# ---- 3. Runtime: same Ubuntu as the official image, binary + CPU libraries + weights ----
FROM ubuntu:24.04
ARG MODEL
# ollama finds its libraries at <binary dir>/../lib/ollama, so keep the two paths together
COPY --from=ollama /usr/bin/ollama /usr/bin/ollama
COPY --from=ollama /usr/lib/ollama /usr/lib/ollama
COPY --from=weights /models /models

# OLLAMA_HOST            listen on all interfaces, port 8080 (Cloud Run's default $PORT)
# OLLAMA_MODELS          where the weights from stage 1 live
# OLLAMA_KEEP_ALIVE=-1   never unload the model once it is in memory
# OLLAMA_CONTEXT_LENGTH  prompt (~400 tokens) + script (~500, at most 1024) fits; each
#                        parallel slot reserves its own context, so this bounds memory
# OLLAMA_NUM_PARALLEL    requests decoded at the same time (= script variants per brief);
#                        the deploy command sets it from config
# OLLAMA_NO_CLOUD=1      no calls to ollama.com (cloud models, recommendations); the image
#                        has no CA certificates and needs no internet at run time
# SERVED_MODEL           which tag this image carries, for humans and checks
ENV OLLAMA_HOST=0.0.0.0:8080 \
    OLLAMA_MODELS=/models \
    OLLAMA_KEEP_ALIVE=-1 \
    OLLAMA_CONTEXT_LENGTH=4096 \
    OLLAMA_NUM_PARALLEL=3 \
    OLLAMA_NO_CLOUD=1 \
    SERVED_MODEL=${MODEL}

EXPOSE 8080
ENTRYPOINT ["/usr/bin/ollama"]
CMD ["serve"]
