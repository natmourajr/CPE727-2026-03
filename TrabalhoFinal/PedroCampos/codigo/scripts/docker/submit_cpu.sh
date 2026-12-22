#!/bin/bash
# Docker: todos os folds em sequência, num único container sem GPU.
# Equivalente a scripts/submit_cpu.sh.
# Uso:
#   ./scripts/docker/submit_cpu.sh et2_eta2 1 Kfold_R3GAN_crack_el

REGIAO="${1:?Informe a região, ex.: et2_eta2}"
TARGET="${2:?Informe o target (0 ou 1)}"
NOME="${3:?Informe o nome do treino}"

WGAN_GPUS=""
source "$(dirname "$0")/_comum.sh"
construir_imagem

LOG="$LOG_DIR/kfold_cpu_${NOME}_$(date +%Y%m%d_%H%M%S).log"
echo "📝 Log: $LOG"
docker_run -- python -u -m training.train_kfold --regiao "$REGIAO" --target "$TARGET" --nome "$NOME" 2>&1 | tee "$LOG"
