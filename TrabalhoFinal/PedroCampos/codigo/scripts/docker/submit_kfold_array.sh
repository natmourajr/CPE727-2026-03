#!/bin/bash
# Docker: um container por fold. Equivalente a scripts/submit_kfold_array.sh.
# O --array do SLURM vira as variáveis FOLDS (padrão 0-9) e PARALELO (padrão 1).
# Argumentos: região, target (0 jets, 1 elétrons), nome do treino e, opcional, o modelo
# (chave de models.MODELOS) seguido de overrides --set CHAVE=JSON.
# Uso:
#   ./scripts/docker/submit_kfold_array.sh et2_eta2 1 Kfold_R3GAN_crack_el
#   ./scripts/docker/submit_kfold_array.sh et2_eta2 1 Kfold_R3GAN_Base_crack_el R3GAN_Base
#   ./scripts/docker/submit_kfold_array.sh et2_eta2 1 Kfold_X R3GAN_Coord --set SCHEDULER_G_KWARGS.eta_min=5e-5
#   FOLDS=3,7 ./scripts/docker/submit_kfold_array.sh et2_eta2 1 Kfold_R3GAN_crack_el        # apenas os folds 3 e 7
#   FOLDS=0-9 PARALELO=2 ./scripts/docker/submit_kfold_array.sh et2_eta2 1 Kfold_R3GAN_crack_el

REGIAO="${1:?Informe a região, ex.: et2_eta2}"
TARGET="${2:?Informe o target (0 ou 1)}"
NOME="${3:?Informe o nome do treino}"
MODEL="${4:-}"
EXTRA=("${@:5}")

source "$(dirname "$0")/_comum.sh"
construir_imagem

INICIO="$(date +%Y%m%d_%H%M%S)"
um_fold() {
    local log="$LOG_DIR/kfold_${NOME}_${INICIO}_fold$1.log"
    echo "▶️  fold $1 (log: $log)"
    docker_run -- python -m training.train_kfold --regiao "$REGIAO" --target "$TARGET" --nome "$NOME" --fold "$1" \
        ${MODEL:+--model "$MODEL"} "${EXTRA[@]}" > "$log" 2>&1
}
rodar_folds "${FOLDS:-0-9}" "${PARALELO:-1}" um_fold
