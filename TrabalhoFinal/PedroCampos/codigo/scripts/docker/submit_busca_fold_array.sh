#!/bin/bash
# Docker: folds de um trial da busca de hiperparâmetros, um container por fold.
# Equivalente a scripts/submit_busca_fold_array.sh (uso manual: refazer folds de um trial).
# Depois dos folds, junte o trial com `python -m training.arch_search --fechar --trial N`
# no cluster: o --fechar lança o próximo trial via sbatch, que não existe no container.
# Uso:
#   FOLDS=3,7 ./scripts/docker/submit_busca_fold_array.sh <trial>
#   PARALELO=2 ./scripts/docker/submit_busca_fold_array.sh <trial>

TRIAL="${1:?Informe o número do trial}"

source "$(dirname "$0")/_comum.sh"
construir_imagem

INICIO="$(date +%Y%m%d_%H%M%S)"
um_fold() {
    local log="$LOG_DIR/busca_trial${TRIAL}_${INICIO}_fold$1.log"
    echo "▶️  fold $1 (log: $log)"
    docker_run -e PYTHONUNBUFFERED=1 -- \
        python -m training.arch_search --fold "$1" --trial "$TRIAL" > "$log" 2>&1
}
rodar_folds "${FOLDS:-0-9}" "${PARALELO:-1}" um_fold
