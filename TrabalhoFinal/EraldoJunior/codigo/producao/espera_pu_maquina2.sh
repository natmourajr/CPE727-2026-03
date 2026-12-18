#!/bin/bash
docker wait lzt-reco0_maquina2 >/dev/null
cd ~/lzt-trabalho-dl/lorenzetti/production/trabalho-dl && bash launch.sh pu_maquina2
