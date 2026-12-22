# Imagem para rodar o repositório em container (GPU via NVIDIA Container Toolkit).
# Mesma versão de torch/CUDA do env conda "wgan" (torch 2.7.1 + cu118, Python 3.11).
#
# Build:
#   docker build -t wgan .
#
# Os caminhos de dados de config.py são absolutos; monte-os nos mesmos lugares:
#   docker run --gpus all --rm -it \
#     -v /home/pedro.campos/Desktop/DADOS/RINGER-NO-RESTRICT:/home/pedro.campos/Desktop/DADOS/RINGER-NO-RESTRICT:ro \
#     -v /mnt/shared/storage03/projects/cern/data/pedro.campos:/mnt/shared/storage03/projects/cern/data/pedro.campos \
#     -v "$PWD/outputs":/app/outputs \
#     wgan python -m training.train_kfold --regiao et2_eta2 --target 1 --nome teste
#
# Jupyter:
#   docker run --gpus all --rm -it -p 8888:8888 <volumes acima> wgan \
#     jupyter lab --ip=0.0.0.0 --port=8888 --no-browser --allow-root

FROM pytorch/pytorch:2.7.1-cuda11.8-cudnn9-runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MPLBACKEND=Agg \
    PYTHONPATH=/app

WORKDIR /app

# torch já vem na imagem base; instala o resto do requirements.txt
COPY requirements.txt .
RUN grep -v -E '^\s*torch\s*$' requirements.txt > /tmp/req.txt \
    && pip install -r /tmp/req.txt \
    && rm /tmp/req.txt

COPY . .

RUN mkdir -p outputs/slurm outputs/checkpoints

CMD ["bash"]
