#!/bin/bash
#SBATCH --job-name=busca_cpu
#SBATCH --output=outputs/slurm/busca_cpu_%j.out
#SBATCH --error=outputs/slurm/busca_cpu_%j.err
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=40

# Busca de hiperparâmetros inteira num único job (CPU Large): cada trial roda
# N_PROCESSOS folds em paralelo, com THREADS_POR_PROCESSO threads cada
# (training/config_search.py). Ajuste --cpus-per-task para N_PROCESSOS × THREADS_POR_PROCESSO.
# Relançar o script retoma o estudo: um trial interrompido continua dos folds que faltam.
# Uso:
#   sbatch scripts/submit_busca_cpu.sh

source ~/miniconda3/etc/profile.d/conda.sh
conda activate wgan

cd ~/Desktop/WGAN
mkdir -p outputs/slurm

export PYTHONUNBUFFERED=1
python -m training.arch_search --local
