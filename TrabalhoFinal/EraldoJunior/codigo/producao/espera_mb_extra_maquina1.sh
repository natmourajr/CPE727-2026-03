#!/bin/bash
# Espera a fila pu_maquina1 terminar e dispara a fila mb_extra_maquina1.
docker wait lzt-pu_maquina1 >/dev/null
cd ~/lzt-trabalho-dl/lorenzetti/production/trabalho-dl && bash launch.sh mb_extra_maquina1
