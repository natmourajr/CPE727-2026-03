#!/bin/bash
#SBATCH --job-name=busca_fechar
#SBATCH --output=outputs/slurm/busca_fechar_%j.out
#SBATCH --error=outputs/slurm/busca_fechar_%j.err
#SBATCH --partition=cpu

# Junta os folds de um trial da busca, informa o resultado ao Optuna e lança o
# próximo trial (ou reenvia os folds que falharam). Submetido com
# --dependency=afterany pelo próprio training/arch_search.py.
# Uso manual (retomar uma cadeia que parou):
#   sbatch scripts/submit_busca_fechar.sh <trial>

TRIAL="${1:?Informe o número do trial}"

source ~/miniconda3/etc/profile.d/conda.sh
conda activate wgan

cd ~/Desktop/WGAN
mkdir -p outputs/slurm

export PYTHONUNBUFFERED=1
python -m training.arch_search --fechar --trial "$TRIAL"
