#!/bin/bash
# Docker: distâncias de Wasserstein entre pares, um container por fold, sem GPU.
# Equivalente a scripts/submit_wass_pairs_array.sh. Precisa de MNT_DIR (WGAN_MNT_DIR) no host.
# Uso:
#   ./scripts/docker/submit_wass_pairs_array.sh
#   FOLDS=3,7 ./scripts/docker/submit_wass_pairs_array.sh      # apenas os folds 3 e 7
#   PARALELO=2 ./scripts/docker/submit_wass_pairs_array.sh     # 2 folds ao mesmo tempo

WGAN_GPUS=""
source "$(dirname "$0")/_comum.sh"
construir_imagem

INICIO="$(date +%Y%m%d_%H%M%S)"
um_fold() {
    local log="$LOG_DIR/wass_${INICIO}_fold$1.log"
    echo "▶️  fold $1 (log: $log)"
    docker_run --memory=12g -e PYTHONUNBUFFERED=1 -- \
        python -u -m analise.calc_wass_pairs --fold "$1" > "$log" 2>&1
}
rodar_folds "${FOLDS:-0-9}" "${PARALELO:-1}" um_fold
