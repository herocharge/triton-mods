# ---- Base CUDA image ----
FROM nvidia/cuda:12.1.1-cudnn8-runtime-ubuntu22.04

# ---- System deps ----
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y \
    python3 \
    python3-pip \
    python3-dev \
    git \
    build-essential \
    cmake \
    ninja-build \
    && rm -rf /var/lib/apt/lists/*

# ---- Python defaults ----
RUN ln -s /usr/bin/python3 /usr/bin/python
RUN python -m pip install --upgrade pip

# ---- Set workdir ----
WORKDIR /workspace

# ---- Copy repo ----
COPY . /workspace

# ---- Install Python deps (if present) ----
RUN if [ -f requirements.txt ]; then pip install -r requirements.txt; fi

# ---- Optional: install PyTorch CUDA explicitly ----
# Comment this out if your repo already pins torch
RUN pip install torch torchvision torchaudio \
    --index-url https://download.pytorch.org/whl/cu121

# ---- Default command ----
CMD ["/bin/bash"]
