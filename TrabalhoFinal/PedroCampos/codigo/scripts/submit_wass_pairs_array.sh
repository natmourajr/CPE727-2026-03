#!/bin/bash
#SBATCH --job-name=wass_pairs
#SBATCH --output=outputs/slurm/wass_%A_fold%a.out
#SBATCH --error=outputs/slurm/wass_%A_fold%a.err
#SBATCH --partition=cpu
#SBATCH --mem=12G
#SBATCH --array=0-9

# Um job por fold para analise/calc_random.py (distâncias de Wasserstein entre todos os pares).
# O intervalo de --array deve cobrir 0 a N_FOLDS - 1 do treino k-fold; %2 limita a 2 folds ao mesmo tempo.
# Uso:
#   sbatch scripts/submit_wass_pairs_array.sh
#   sbatch --array=3,7 scripts/submit_wass_pairs_array.sh    # apenas os folds 3 e 7

source ~/miniconda3/etc/profile.d/conda.sh
conda activate wgan

cd ~/Desktop/WGAN
mkdir -p outputs/slurm

export PYTHONUNBUFFERED=1
python -u -m analise.calc_wass_pairs --fold "$SLURM_ARRAY_TASK_ID"
