#!/bin/bash
# Docker: busca de hiperparâmetros inteira num único container de CPU (--local).
# Equivalente a scripts/submit_busca_cpu.sh. CPUS limita os núcleos do container (padrão 40);
# ajuste para N_PROCESSOS × THREADS_POR_PROCESSO de training/config_search.py.
# Relançar o script retoma o estudo.
# Uso:
#   ./scripts/docker/submit_busca_cpu.sh
#   CPUS=16 ./scripts/docker/submit_busca_cpu.sh

WGAN_GPUS=""
source "$(dirname "$0")/_comum.sh"
construir_imagem

LOG="$LOG_DIR/busca_cpu_$(date +%Y%m%d_%H%M%S).log"
echo "📝 Log: $LOG"
docker_run --cpus="${CPUS:-40}" -- python -m training.arch_search --local 2>&1 | tee "$LOG"
