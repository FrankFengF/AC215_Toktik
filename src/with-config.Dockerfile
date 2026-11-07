# Adds config/pipeline.yaml to an already built stage image, for runs with no compose
# mount (Vertex AI). Compose builds and `make pipeline` do not use this file.
# docker build -f src/with-config.Dockerfile --build-arg BASE_IMAGE=scriptcue/scorer:latest -t <tag> config
ARG BASE_IMAGE
FROM ${BASE_IMAGE}

COPY pipeline.yaml /app/config/pipeline.yaml
