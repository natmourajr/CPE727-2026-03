#!/bin/bash
# Fila extra da maquina1: +1 bloco de mb10 (40 eventos, semente 400002), para a biblioteca chegar a 160
# eventos de mb10 (decisão do Eraldo, 2026-11-08). Roda depois da fila pu_maquina1.
D=/workspaces/lorenzetti/production/trabalho-dl
bash $D/prod.sh sim mb10 2 2 40 40
