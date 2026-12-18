#!/bin/bash
#SBATCH --job-name=lr_fixa
#SBATCH --output=outputs/slurm/lr_fixa_%x_%A_%a.out
#SBATCH --error=outputs/slurm/lr_fixa_%x_%A_%a.err
#SBATCH --partition=gpu
#SBATCH --array=0-2

# LR fixa e eta_min maior, fold 0 (elétrons, et2_eta2). Complementa submit_r3gan_gamma.sh.
#   0: R3GAN gamma_final 0.02 + eta_min = 0.2*lr (G 1e-5, C 4e-5)
#   1: R3GAN gamma_final 0.02 + LR fixa
#   2: WGAN_GP_Base + LR fixa
# Uso: sbatch scripts/submit_lr_fixa.sh
source ~/miniconda3/etc/profile.d/conda.sh
conda activate wgan
cd ~/Desktop/WGAN

LR_FIXA=(--set SCHEDULER_G_KWARGS.eta_min=5e-5 --set SCHEDULER_C_KWARGS.eta_min=2e-4)
case "$SLURM_ARRAY_TASK_ID" in
  0) NOME=Diag_R3GAN_g0p02_etamin0p2; MODEL=R3GAN_Base
     SETS=(--set HIPERPARAMETROS.gamma_final=0.02 --set SCHEDULER_G_KWARGS.eta_min=1e-5 --set SCHEDULER_C_KWARGS.eta_min=4e-5) ;;
  1) NOME=Diag_R3GAN_g0p02_lr_fixa; MODEL=R3GAN_Base
     SETS=(--set HIPERPARAMETROS.gamma_final=0.02 "${LR_FIXA[@]}") ;;
  2) NOME=Diag_WGAN_GP_lr_fixa; MODEL=WGAN_GP_Base
     SETS=("${LR_FIXA[@]}") ;;
esac

python -m training.train_kfold --regiao et2_eta2 --target 1 --nome "$NOME" --fold 0 --model "$MODEL" "${SETS[@]}"
