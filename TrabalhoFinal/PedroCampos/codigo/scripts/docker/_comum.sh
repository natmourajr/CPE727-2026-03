#!/bin/bash
# Funções comuns aos scripts de scripts/docker/. É carregado com `source`; não execute direto.
#
# Variáveis de ambiente (todas opcionais):
#   WGAN_IMAGEM     nome da imagem                       (padrão: wgan)
#   WGAN_DATA_PATH  pasta dos dados no host              (padrão: DATA_PATH de config.py)
#   WGAN_MNT_DIR    pasta MNT_DIR no host                (padrão: MNT_DIR de config.py)
#   WGAN_GPUS       valor de --gpus; vazio roda sem GPU  (padrão: all)
#   WGAN_NO_BUILD=1 não reconstrói a imagem antes de rodar

set -eo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
IMAGEM="${WGAN_IMAGEM:-wgan}"

# Caminhos fixos de config.py: dentro do container os dados ficam sempre aqui.
DATA_CONTAINER="/home/pedro.campos/Desktop/DADOS/RINGER-NO-RESTRICT"
MNT_CONTAINER="/mnt/shared/storage03/projects/cern/data/pedro.campos"
DATA_HOST="${WGAN_DATA_PATH:-$DATA_CONTAINER}"
MNT_HOST="${WGAN_MNT_DIR:-$MNT_CONTAINER}"
GPUS="${WGAN_GPUS-all}"

LOG_DIR="$REPO/outputs/docker"
mkdir -p "$LOG_DIR" "$REPO/outputs"

# Reconstrói a imagem para que o container use o código atual (o pip fica em cache).
construir_imagem() {
    if [ "${WGAN_NO_BUILD:-0}" != "1" ]; then
        docker build -q -t "$IMAGEM" "$REPO" >/dev/null
    fi
}

# Uso: docker_run [opções do docker run] -- comando ...
# Monta dados, MNT_DIR e outputs/; roda com o usuário do host para não criar arquivos de root.
docker_run() {
    local opcoes=()
    while [ $# -gt 0 ] && [ "$1" != "--" ]; do opcoes+=("$1"); shift; done
    shift
    local volumes=(-v "$REPO/outputs:/app/outputs")
    [ -d "$DATA_HOST" ] && volumes+=(-v "$DATA_HOST:$DATA_CONTAINER:ro")
    [ -d "$MNT_HOST" ]  && volumes+=(-v "$MNT_HOST:$MNT_CONTAINER")
    docker run --rm --init \
        ${GPUS:+--gpus "$GPUS"} \
        --shm-size=8g \
        --user "$(id -u):$(id -g)" -e HOME=/tmp \
        "${volumes[@]}" "${opcoes[@]}" \
        "$IMAGEM" "$@"
}

# Uso: rodar_folds <folds> <paralelo> <função>
# Substitui o --array do SLURM: chama "<função> <fold>" para cada fold de <folds>
# (ex.: "0-9", "3,7", "0-4,8"), com no máximo <paralelo> ao mesmo tempo.
rodar_folds() {
    local lista="$1" paralelo="$2" funcao="$3" folds=() parte
    IFS=',' read -ra partes <<< "$lista"
    for parte in "${partes[@]}"; do
        if [[ "$parte" == *-* ]]; then
            folds+=($(seq "${parte%-*}" "${parte#*-}"))
        else
            folds+=("$parte")
        fi
    done
    local falhas=0
    for fold in "${folds[@]}"; do
        while [ "$(jobs -rp | wc -l)" -ge "$paralelo" ]; do wait -n || falhas=$((falhas + 1)); done
        "$funcao" "$fold" &
    done
    while [ "$(jobs -rp | wc -l)" -gt 0 ]; do wait -n || falhas=$((falhas + 1)); done
    if [ "$falhas" -gt 0 ]; then
        echo "❌ $falhas fold(s) falharam; veja os logs em $LOG_DIR"
        return 1
    fi
}
