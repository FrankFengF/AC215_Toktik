# model_server (M3.7, M4) -- the generator (the SFT model since M4) as an Ollama server
# with the weights inside.
#
# Purpose : Serve one Ollama model (serving.model in config/pipeline.yaml) over HTTP on :8080,
#           for Cloud Run. api_service (MODEL_MODE=remote) calls its /api/chat.
#           Deviation from the python:3.11-slim + uv convention: this image runs no Python
#           code, it is the Ollama server itself (decisions.md 2026-11-10).
# Inputs  : build arg MODEL, an Ollama tag (serving.model in config); build context `gguf`,
#           a folder with our GGUF + Modelfile, or empty to pull MODEL from ollama.com
#           (the Makefile fills it from serving.model_gguf: `make model-files`)
# Outputs : image that answers POST /api/chat and GET /api/tags on port 8080
# Run     : make model-server        (build for this machine and run on http://localhost:8080)
#           make push-model          (build for linux/amd64 and push; then make deploy-model)
#
# The weights are added at BUILD time, so a cold start on Cloud Run downloads nothing.
# Deployed on Cloud Run CPU (8 vCPU), since the L4 quota was denied; on an NVIDIA L4 when
# serving.model_server.gpu is 1. Without a GPU (Cloud Run CPU, a laptop) it runs on the CPU.

ARG OLLAMA_VERSION=0.40.15

# ---- 1. Get the weights on the build machine's own architecture ----
# Model files are plain data (no CPU-specific code), so this stage runs natively even when
# the final image is linux/amd64 and the build runs on an arm64 Mac: no slow emulation.
# Two sources, chosen by what the `gguf` build context holds (the Makefile fills it):
#   Modelfile + GGUF (serving.model_gguf, our SFT export) -> `ollama create MODEL`
#   empty                                                 -> `ollama pull MODEL` (ollama.com)
# The context is bind-mounted, not copied, so the 1.3 GB GGUF is not stored twice.
FROM --platform=$BUILDPLATFORM ollama/ollama:${OLLAMA_VERSION} AS weights
ARG MODEL
ENV OLLAMA_MODELS=/models
# Start a temporary server, wait until it answers, then create or pull the model; the server
# dies with the stage.
RUN --mount=type=bind,from=gguf,target=/gguf \
    test -n "$MODEL" || (echo "build arg MODEL is required, e.g. qwen3.5:2b" && exit 1); \
    ollama serve > /tmp/serve.log 2>&1 & \
    for i in $(seq 1 30); do ollama list > /dev/null 2>&1 && break; sleep 1; done; \
    if [ -f /gguf/Modelfile ]; then cd /gguf && ollama create "$MODEL" -f Modelfile; \
    else ollama pull "$MODEL"; fi

# ---- 2. Ollama with only the GPU back end Cloud Run can use (target architecture) ----
# Cloud Run's GPU driver is 580 (CUDA 13.0), so the CUDA 13 back end is kept; the CUDA 12,
# MLX and Vulkan ones would never load. Deleting files does not shrink THIS stage (layers only
# add), which is why stage 3 copies what is left into a fresh base. The test fails the build
# if a new Ollama version renames the directory, instead of shipping a CPU-only image.
FROM ollama/ollama:${OLLAMA_VERSION} AS ollama
RUN test -d /usr/lib/ollama/cuda_v13 || (ls /usr/lib/ollama; echo "no cuda_v13 back end" && exit 1); \
    rm -rf /usr/lib/ollama/cuda_v12 /usr/lib/ollama/mlx_* /usr/lib/ollama/vulkan /usr/lib/ollama/include

# ---- 3. Runtime: same Ubuntu as the official image, binary + libraries + weights ----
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
# NVIDIA_* / LD_LIBRARY_PATH  as in the official image (a fresh base does not inherit them):
#                        expose the GPU to the container and find the driver Cloud Run mounts
ENV NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    LD_LIBRARY_PATH=/usr/local/nvidia/lib:/usr/local/nvidia/lib64 \
    OLLAMA_HOST=0.0.0.0:8080 \
    OLLAMA_MODELS=/models \
    OLLAMA_KEEP_ALIVE=-1 \
    OLLAMA_CONTEXT_LENGTH=4096 \
    OLLAMA_NUM_PARALLEL=3 \
    OLLAMA_NO_CLOUD=1 \
    SERVED_MODEL=${MODEL}

EXPOSE 8080
ENTRYPOINT ["/usr/bin/ollama"]
CMD ["serve"]
