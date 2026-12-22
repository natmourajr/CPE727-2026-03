#!/bin/bash
#SBATCH --job-name=busca_fold
#SBATCH --output=outputs/slurm/busca_%A_fold%a.out
#SBATCH --error=outputs/slurm/busca_%A_fold%a.err
#SBATCH --partition=gpu

# Um fold de um trial da busca de hiperparâmetros (training/arch_search.py).
# Submetido por `python -m training.arch_search --iniciar` e pelo job fechar, que
# definem --array (folds) e o %N (N_PARALELO de training/config_search.py).
# Uso manual (reenviar folds de um trial):
#   sbatch --array=3,7 scripts/submit_busca_fold_array.sh <trial>

TRIAL="${1:?Informe o número do trial}"

source ~/miniconda3/etc/profile.d/conda.sh
conda activate wgan

cd ~/Desktop/WGAN
mkdir -p outputs/slurm

export PYTHONUNBUFFERED=1
python -m training.arch_search --fold "$SLURM_ARRAY_TASK_ID" --trial "$TRIAL"
