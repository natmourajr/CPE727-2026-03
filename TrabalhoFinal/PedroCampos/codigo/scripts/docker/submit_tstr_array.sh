#!/bin/bash
# Docker: TSTR, um container por fold externo. Equivalente a scripts/submit_tstr_array.sh.
# MLP roda sem GPU (4 CPUs e 16 GB por fold, como no SLURM); CNN usa GPU.
# Uso:
#   ./scripts/docker/submit_tstr_array.sh et2_eta2
#   ./scripts/docker/submit_tstr_array.sh et2_eta2 CNN
#   ./scripts/docker/submit_tstr_array.sh et2_eta2 MLP --aumentacao
#   FOLDS=0 ./scripts/docker/submit_tstr_array.sh et2_eta2            # apenas o fold 0
#   PARALELO=4 ./scripts/docker/submit_tstr_array.sh et2_eta2         # 4 folds ao mesmo tempo (padrão 5)

REGIAO="${1:?Informe a região, ex.: et2_eta2}"
MODELO="${2:-MLP}"
EXTRA="${3:-}"   # --aumentacao: real + sintético

[ "$MODELO" = "CNN" ] || WGAN_GPUS=""
source "$(dirname "$0")/_comum.sh"
construir_imagem

INICIO="$(date +%Y%m%d_%H%M%S)"
um_fold() {
    local log="$LOG_DIR/tstr_${MODELO}_${INICIO}_fold$1.log"
    echo "▶️  fold $1 (log: $log)"
    docker_run --cpus=4 --memory=16g -- \
        python -m TSTR.treino --regiao "$REGIAO" --fold "$1" --modelo "$MODELO" $EXTRA > "$log" 2>&1
}
rodar_folds "${FOLDS:-0-9}" "${PARALELO:-5}" um_fold
