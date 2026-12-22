#!/bin/bash
# Fila da maquina1: Z->ee, depois a outra metade dos jatos.
P=/workspaces/lorenzetti/production/trabalho-dl/prod.sh
bash $P sim zee  0 11 500 40   # Z->ee, blocos 0-11 (6000 eventos, ~9-10k elétrons)
bash $P sim jets 6 11 500 40   # jatos, blocos 6-11 (3000 eventos)
