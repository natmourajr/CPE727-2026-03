#!/bin/bash
#SBATCH --job-name=tstr
#SBATCH --output=outputs/slurm/tstr_%A_fold%a.out
#SBATCH --error=outputs/slurm/tstr_%A_fold%a.err
#SBATCH --partition=cpu
#SBATCH --array=0-9%5
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G

# Um job por fold externo (fold das GANs), com todas as MLPs desse fold:
# (1 + nº de FONTES_SINTETICAS) × N_FOLDS_INTERNOS × N_INITS treinos. O intervalo de --array deve cobrir
# 0 a N_FOLDS - 1 das WGANs. A região é uma chave de REGIOES em TSTR/config.py.
# Uso:
#   sbatch scripts/submit_tstr_array.sh et2_eta2
#   sbatch --array=0 scripts/submit_tstr_array.sh et2_eta2       # apenas o fold 0
#   sbatch --array=0-9%4 scripts/submit_tstr_array.sh et2_eta2   # no máximo 4 folds ao mesmo tempo

# CNN, em GPU (conferir antes o limite de 5 GPUs com squeue):
#   sbatch --partition=gpu --exclude=caloba65 scripts/submit_tstr_array.sh et2_eta2 CNN

REGIAO="${1:?Informe a região, ex.: sbatch scripts/submit_tstr_array.sh et2_eta2}"
MODELO="${2:-MLP}"
EXTRA="${3:-}"   # --aumentacao: real + sintético

source ~/miniconda3/etc/profile.d/conda.sh
conda activate wgan

cd ~/Desktop/WGAN
mkdir -p outputs/slurm

python -m TSTR.treino --regiao "$REGIAO" --fold "$SLURM_ARRAY_TASK_ID" --modelo "$MODELO" $EXTRA
