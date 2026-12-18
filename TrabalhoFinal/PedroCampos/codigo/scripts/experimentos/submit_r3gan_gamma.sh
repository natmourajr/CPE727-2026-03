#!/bin/bash
#SBATCH --job-name=r3gan_gamma
#SBATCH --output=outputs/slurm/r3gan_gamma_%x_%A_%a.out
#SBATCH --error=outputs/slurm/r3gan_gamma_%x_%A_%a.err
#SBATCH --partition=gpu
#SBATCH --array=0-2

# Diagnóstico da piora da R3GAN após a época ~150: fold 0, uma variante por tarefa.
#   0: gamma constante 0.05      1: gamma_final 0.02      2: LR constante (gamma decai como no baseline)
# Uso: sbatch scripts/submit_r3gan_gamma.sh
source ~/miniconda3/etc/profile.d/conda.sh
conda activate wgan
cd ~/Desktop/WGAN

case "$SLURM_ARRAY_TASK_ID" in
  0) NOME=Diag_R3GAN_gamma_const; SETS=(--set HIPERPARAMETROS.gamma_final=0.05) ;;
  1) NOME=Diag_R3GAN_gamma_final_0p02; SETS=(--set HIPERPARAMETROS.gamma_final=0.02) ;;
  2) NOME=Diag_R3GAN_lr_const; SETS=(--set SCHEDULER_G_KWARGS.eta_min=5e-5 --set SCHEDULER_C_KWARGS.eta_min=2e-4) ;;
esac

python -m training.train_kfold --regiao et2_eta2 --target 1 --nome "$NOME" --fold 0 --model R3GAN_Base "${SETS[@]}"
