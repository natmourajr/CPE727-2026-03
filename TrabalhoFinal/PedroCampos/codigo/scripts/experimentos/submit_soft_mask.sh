#!/bin/bash
#SBATCH --job-name=soft_mask
#SBATCH --output=outputs/slurm/kfold_%x_%A_fold%a.out
#SBATCH --error=outputs/slurm/kfold_%x_%A_fold%a.err
#SBATCH --partition=gpu
#SBATCH --array=0-29%5

# V4: Soft aditivo + máscara de anéis constantes sobre a v2 (PLANO.md, seções 4 e 7): Coord + otimização v2, crack de elétrons (et2_eta2), 10 folds.
# Índice do array = 10 * modelo + fold:  0-9 WGAN-GP, 10-19 R3GAN, 20-29 B-VAE.
#   WGAN-GP: LR fixa (G 5e-5, C 2e-4); R3GAN: LR fixa + gamma_final 0.02;
#   B-VAE: sigma do decoder compartilhado + LR constante 5e-5.
# Uso: sbatch scripts/experimentos/submit_soft_mask.sh
source ~/miniconda3/etc/profile.d/conda.sh
conda activate wgan
cd ~/Desktop/WGAN
mkdir -p outputs/slurm

FOLD=$((SLURM_ARRAY_TASK_ID % 10))
LR_G=(--set SCHEDULER_G_KWARGS.eta_min=5e-5)
LR_GC=("${LR_G[@]}" --set SCHEDULER_C_KWARGS.eta_min=2e-4)
case $((SLURM_ARRAY_TASK_ID / 10)) in
  0) NOME=Kfold_WGAN_GP_Coord_Soft_Mask_crack_el; MODEL=WGAN_GP_Coord_Soft_Mask
     SETS=("${LR_GC[@]}") ;;
  1) NOME=Kfold_R3GAN_Coord_Soft_Mask_crack_el; MODEL=R3GAN_Coord_Soft_Mask
     SETS=(--set HIPERPARAMETROS.gamma_final=0.02 "${LR_GC[@]}") ;;
  2) NOME=Kfold_BVAE_Coord_Soft_Mask_crack_el; MODEL=BVAE_Coord_Soft_Mask
     SETS=(--set HIPERPARAMETROS.sigma_decoder='"compartilhado"' "${LR_G[@]}") ;;
esac

python -m training.train_kfold --regiao et2_eta2 --target 1 --nome "$NOME" --fold "$FOLD" --model "$MODEL" "${SETS[@]}"
