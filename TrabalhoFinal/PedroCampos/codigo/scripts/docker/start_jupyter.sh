#!/bin/bash
# Docker: sobe o Jupyter Lab num container e imprime o link pronto.
# Equivalente a scripts/start_jupyter.sh, sem SLURM: roda na máquina onde for chamado.
# O repositório inteiro é montado em /app, então notebooks editados ficam salvos no host.
# Uso:
#   ./scripts/docker/start_jupyter.sh [gpu|cpu] [porta]     # padrão: gpu 8888
# Ctrl+C encerra o Jupyter e remove o container.

MODO="${1:-gpu}"
PORTA="${2:-8888}"

[ "$MODO" = "gpu" ] || WGAN_GPUS=""
source "$(dirname "$0")/_comum.sh"
construir_imagem

# Primeira porta livre a partir de PORTA
while (exec 3<>"/dev/tcp/127.0.0.1/$PORTA") 2>/dev/null; do PORTA=$((PORTA + 1)); done

TOKEN="$(head -c 24 /dev/urandom | od -An -tx1 | tr -d ' \n')"
NOME_CONTAINER="jupyter_${USER}_$$"

clear
echo "=============================================================================="
echo "🎉 JUPYTER LAB (docker, $MODO)"
echo "=============================================================================="
echo "🔗 http://localhost:${PORTA}/lab?token=${TOKEN}"
echo "🛑 Pressione [Ctrl + C] para encerrar o Jupyter e remover o container."
echo "=============================================================================="

docker_run -it --name "$NOME_CONTAINER" -p "127.0.0.1:${PORTA}:8888" -v "$REPO:/app" -- \
    jupyter lab --no-browser --ip=0.0.0.0 --port=8888 --ServerApp.token="$TOKEN"
