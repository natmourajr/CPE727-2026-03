#!/bin/bash
# Espera a fila pu_maquina2 terminar e dispara a fila mb_extra_maquina2.
docker wait lzt-pu_maquina2 >/dev/null
cd ~/lzt-trabalho-dl/lorenzetti/production/trabalho-dl && bash launch.sh mb_extra_maquina2
