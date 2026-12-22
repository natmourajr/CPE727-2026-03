#!/bin/bash
#SBATCH --job-name=e2_v10
#SBATCH --output=outputs/slurm/kfold_%x_%A_fold%a.out
#SBATCH --error=outputs/slurm/kfold_%x_%A_fold%a.err
#SBATCH --partition=gpu
#SBATCH --array=0-19%5

# Etapa 2, Fase 2 (etapa2.md, decisão de 10/12): V10 = V3 + zero-inflated nas duas GANs, 10 folds, 300 épocas.
# Índice = 10 * modelo + fold:  0-9 WGAN-GP, 10-19 R3GAN. Otimização da V3: LR fixa (G 5e-5, C 2e-4);
# R3GAN com gamma_final 0.02. Pastas Kfold_<MODELO>_V10.
# Uso (blocos de 5 em fila): bash scripts/experimentos/fila.sh scripts/experimentos/submit_etapa2_v10gan.sh 20
source ~/miniconda3/etc/profile.d/conda.sh
conda activate wgan
cd ~/Desktop/WGAN
mkdir -p outputs/slurm

FOLD=$((SLURM_ARRAY_TASK_ID % 10))
LR_GC=(--set SCHEDULER_G_KWARGS.eta_min=5e-5 --set SCHEDULER_C_KWARGS.eta_min=2e-4)
case $((SLURM_ARRAY_TASK_ID / 10)) in
  0) MODEL=WGAN_GP_V10; SETS=("${LR_GC[@]}") ;;
  1) MODEL=R3GAN_V10; SETS=(--set HIPERPARAMETROS.gamma_final=0.02 "${LR_GC[@]}") ;;
esac

python -m training.train_kfold --regiao et2_eta2 --target 1 --nome "Kfold_$MODEL" --fold "$FOLD" --model "$MODEL" "${SETS[@]}"
