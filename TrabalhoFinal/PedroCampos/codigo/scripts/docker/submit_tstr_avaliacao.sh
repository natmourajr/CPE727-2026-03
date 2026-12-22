#!/bin/bash
# Docker: tabela longa e tabelão do TSTR, depois de todos os folds treinados.
# Equivalente a scripts/submit_tstr_avaliacao.sh.
# Uso:
#   ./scripts/docker/submit_tstr_avaliacao.sh et2_eta2 CNN
#   ./scripts/docker/submit_tstr_array.sh et2_eta2 && ./scripts/docker/submit_tstr_avaliacao.sh et2_eta2

REGIAO="${1:?Informe a região, ex.: et2_eta2}"
MODELO="${2:-MLP}"
EXTRA="${3:-}"   # --aumentacao: só a tabela longa (folds_long.csv)

WGAN_GPUS=""
source "$(dirname "$0")/_comum.sh"
construir_imagem

LOG="$LOG_DIR/tstr_aval_$(date +%Y%m%d_%H%M%S).log"
echo "📝 Log: $LOG"
docker_run --cpus=2 --memory=8g -- bash -c '
    set -e
    python -m TSTR.avaliacao --regiao "$1" --modelo "$2" $3
    if [ -z "$3" ]; then
        python -m TSTR.report --modelo "$2"
    fi
' _ "$REGIAO" "$MODELO" "$EXTRA" 2>&1 | tee "$LOG"
