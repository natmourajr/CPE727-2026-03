#!/bin/bash
# Dispara uma fila de trabalho num container em segundo plano.
# Uso, no servidor:  launch.sh <fila>     (fila = queue_<fila>.sh nesta pasta)
# Proteções: nice 19 (serviços do host têm prioridade) e limite de memória
# (LZT_MEM, padrão 100g): se estourar, o kernel mata o container, não o host.
# Acompanhar: docker logs -f lzt-<fila>  |  tail ~/lzt-trabalho-dl/data/<amostra>/logs/times.txt
Q=$1
BASE=${LZT_BASE:-$HOME/lzt-trabalho-dl}
mkdir -p $BASE/data
docker run -d --name lzt-$Q --restart no --memory ${LZT_MEM:-100g} \
  -u $(id -u):$(id -g) -e HOME=/tmp -e LD_PRELOAD= \
  -v $BASE/lorenzetti:/workspaces/lorenzetti -v $BASE/data:/data -w /data \
  lorenzetti/lorenzetti:latest \
  nice -n 19 bash /workspaces/lorenzetti/production/trabalho-dl/queue_$Q.sh
