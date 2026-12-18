#!/bin/bash
# Docker: executar no seu COMPUTADOR LOCAL. Conecta por SSH a uma máquina com Docker,
# sobe o Jupyter em container (scripts/docker/start_jupyter.sh) e encaminha a porta.
# Equivalente a scripts/connect_jupyter_local.sh.
# Uso:
#   ./scripts/docker/connect_jupyter_local.sh [gpu|cpu]
#   DOCKER_SSH=usuario@maquina REPO_REMOTO=~/WGAN ./scripts/docker/connect_jupyter_local.sh gpu

set -e

DOCKER_SSH="${DOCKER_SSH:-pedro.campos@login.lps.ufrj.br}"
REPO_REMOTO="${REPO_REMOTO:-~/Desktop/WGAN}"
MODO="${1:-gpu}"
PORTA_REMOTA=8888

LOCAL_PORT=8888
while lsof -Pi :$LOCAL_PORT -sTCP:LISTEN -t >/dev/null 2>&1; do
    LOCAL_PORT=$((LOCAL_PORT + 1))
done

echo "======================================================================"
echo "🔌 Conectando a $DOCKER_SSH e subindo o Jupyter em container ($MODO)..."
echo "🔗 No link impresso, troque a porta por ${LOCAL_PORT} se for diferente."
echo "======================================================================"

ssh -t -L "${LOCAL_PORT}:localhost:${PORTA_REMOTA}" "$DOCKER_SSH" \
    "cd $REPO_REMOTO && ./scripts/docker/start_jupyter.sh $MODO $PORTA_REMOTA"
