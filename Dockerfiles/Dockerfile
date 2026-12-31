FROM nvidia/cuda:12.1.1-cudnn8-devel-ubuntu22.04

ARG DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
    wget curl ca-certificates libglib2.0-0 libgl1 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=continuumio/miniconda3 /opt/conda /opt/conda
ENV PATH=/opt/conda/bin:$PATH

SHELL ["/bin/bash", "-c"]

RUN conda install -y -c conda-forge python=3.12 \
    && conda clean --all -y

WORKDIR /workspace
COPY requirements.txt /workspace/requirements.txt

RUN python3 -m pip install --no-cache-dir \
    torch torchvision --index-url https://download.pytorch.org/whl/cu121 \
    && python3 -m pip install --no-cache-dir -r /workspace/requirements.txt

COPY . /workspace

CMD ["/bin/bash"]
