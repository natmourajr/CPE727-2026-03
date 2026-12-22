#!/bin/bash
#SBATCH --job-name=kfold
#SBATCH --output=outputs/slurm/kfold_%x_%j.out
#SBATCH --error=outputs/slurm/kfold_%x_%j.err
#SBATCH --partition=cpu

# Todos os folds em sequência, num único job de CPU.
# Uso:
#   sbatch scripts/submit_cpu.sh et2_eta2 1 Kfold_R3GAN_crack_el

REGIAO="${1:?Informe a região, ex.: et2_eta2}"
TARGET="${2:?Informe o target (0 ou 1)}"
NOME="${3:?Informe o nome do treino}"

source ~/miniconda3/etc/profile.d/conda.sh
conda activate wgan

cd ~/Desktop/WGAN
mkdir -p outputs/slurm

export PYTHONUNBUFFERED=1
python -u -m training.train_kfold --regiao "$REGIAO" --target "$TARGET" --nome "$NOME"
