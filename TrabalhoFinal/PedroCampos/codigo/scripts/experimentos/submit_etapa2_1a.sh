#!/bin/bash
#SBATCH --job-name=e2_1a
#SBATCH --output=outputs/slurm/kfold_%x_%A_fold%a.out
#SBATCH --error=outputs/slurm/kfold_%x_%A_fold%a.err
#SBATCH --partition=gpu
#SBATCH --array=0-39%5

# Etapa 2, Fase 1a (etapa2.md): crítico não aditivo, 10 folds, 300 épocas, otimização da referência.
# Índice = 10 * caso + fold:  0-9 WGAN-GP V8a, 10-19 WGAN-GP V8b, 20-29 R3GAN V8a, 30-39 R3GAN V8b.
#   WGAN-GP sobre a V3 (LR fixa G 5e-5, C 2e-4); R3GAN sobre a V7 (LR fixa + gamma_final 0.02).
# Pastas Kfold_<MODELO>_V8a / _V8b.
# Uso (blocos de 5 em fila): bash scripts/experimentos/fila.sh scripts/experimentos/submit_etapa2_1a.sh 40 [job anterior]
source ~/miniconda3/etc/profile.d/conda.sh
conda activate wgan
cd ~/Desktop/WGAN
mkdir -p outputs/slurm

FOLD=$((SLURM_ARRAY_TASK_ID % 10))
LR_GC=(--set SCHEDULER_G_KWARGS.eta_min=5e-5 --set SCHEDULER_C_KWARGS.eta_min=2e-4)
case $((SLURM_ARRAY_TASK_ID / 10)) in
  0) MODEL=WGAN_GP_V8a; SETS=("${LR_GC[@]}") ;;
  1) MODEL=WGAN_GP_V8b; SETS=("${LR_GC[@]}") ;;
  2) MODEL=R3GAN_V8a; SETS=(--set HIPERPARAMETROS.gamma_final=0.02 "${LR_GC[@]}") ;;
  3) MODEL=R3GAN_V8b; SETS=(--set HIPERPARAMETROS.gamma_final=0.02 "${LR_GC[@]}") ;;
esac
NOME=Kfold_$MODEL

python -m training.train_kfold --regiao et2_eta2 --target 1 --nome "$NOME" --fold "$FOLD" --model "$MODEL" "${SETS[@]}"
