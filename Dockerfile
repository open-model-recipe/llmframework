# An image that holds every llmframework command, so nothing is installed on your machine.
#
# Build it once, from this folder:
#   docker build -t llmframework .
#
# Then run any command in it, with your project folder mounted as /work:
#   docker run --rm --gpus all -v ${PWD}:/work llmframework convert raw --license MIT --out data
#   docker run --rm --gpus all -v ${PWD}:/work llmframework train recipe.yaml --data data --eval eval --out runs/one
#
# ${PWD} is the current folder in PowerShell; in other shells write "$PWD". Paths in the command are inside
# your project folder. Leave out --gpus all on a machine with no NVIDIA GPU.

FROM python:3.12-slim

# A C compiler and the C library's headers (libc6-dev: gcc alone cannot find stdlib.h):
# PyTorch compiles some GPU kernels the first time they are used.
# 7-Zip: reads .7z archives, such as a Stack Exchange data dump, which Python cannot.
# git: the GPU kernels for MatMul-free models (mmfreelm) are installed from their repository.
RUN apt-get update \
    && apt-get install -y --no-install-recommends gcc libc6-dev 7zip git \
    && rm -rf /var/lib/apt/lists/*

# A graphics card too old for current PyTorch builds (GTX 10-series and earlier) needs an older build:
#   docker build -t llmframework --build-arg TORCH="torch==2.14.1 torchvision torchaudio --index-url https://download.pytorch.org/whl/cu126" .
ARG TORCH=""
RUN if [ -n "$TORCH" ]; then pip install --no-cache-dir $TORCH; fi

COPY pyproject.toml README.md LICENSE install.py /opt/llmframework/
COPY src /opt/llmframework/src
COPY scripts /opt/llmframework/scripts
# The same installation as on a machine of your own, and the same check: the build fails
# if anything a command needs is missing.
ENV PIP_NO_CACHE_DIR=1
RUN python /opt/llmframework/install.py

WORKDIR /work
ENTRYPOINT ["llmframework"]
