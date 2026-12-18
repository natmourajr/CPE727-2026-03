#!/bin/bash
# =============================================================================
# Script: connect_jupyter_local.sh
# Uso: Executar no terminal do seu COMPUTADOR LOCAL (Laptop / Desktop)
# Objetivo: Conecta no login.lps.ufrj.br, aloca nó de GPU/CPU no cluster,
#           cria o túnel SSH reverso diretamente para o seu PC e entrega o link.
# =============================================================================

set -e

CLUSTER_USER="pedro.campos"
CLUSTER_HOST="login.lps.ufrj.br"
PARTITION="${1:-cpu}"  # 'gpu' ou 'cpu'

LOCAL_PORT=8888
# Se a porta 8888 local estiver ocupada, escolhe uma livre
while lsof -Pi :$LOCAL_PORT -sTCP:LISTEN -t >/dev/null 2>&1; do
    LOCAL_PORT=$((LOCAL_PORT + 1))
done

echo "======================================================================"
echo "🔌 Conectando ao cluster $CLUSTER_HOST..."
echo "⚙️  Alocando nó ($PARTITION) e iniciando Jupyter Lab..."
echo "======================================================================"

# Executa o script no servidor e encaminha a porta diretamente para a máquina local
ssh -t -L "${LOCAL_PORT}:localhost:8888" "${CLUSTER_USER}@${CLUSTER_HOST}" "cd ~/Desktop/WGAN && ./scripts/start_jupyter.sh $PARTITION"

