#!/bin/bash
# Fila da maquina1, etapa 3: segundo bloco de cada biblioteca de minbias (sementes novas), para dobrar a biblioteca.
# mb1 primeiro: termina em ~50 min e serve para conferir cedo que --save-all-hits gravou os hits.
D=/workspaces/lorenzetti/production/trabalho-dl
bash $D/prod.sh sim mb1  1 1 80 40
bash $D/prod.sh sim mb10 1 1 40 40
