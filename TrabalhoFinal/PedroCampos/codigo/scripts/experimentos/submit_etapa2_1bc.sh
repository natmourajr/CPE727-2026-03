#!/bin/bash
#SBATCH --job-name=e2_1bc
#SBATCH --output=outputs/slurm/kfold_%x_%A_fold%a.out
#SBATCH --error=outputs/slurm/kfold_%x_%A_fold%a.err
#SBATCH --partition=gpu
#SBATCH --array=0-6%5

# Etapa 2, fases 1b e 1c (etapa2.md). Mesma configuração das referências.
#   1b, ruído de semente (300 épocas), SEED_TREINO = 1000 ou 2000 (a divisão dos folds não muda):
#     0, 1: R3GAN V7, fold 9, sementes 1000 e 2000      -> Kfold_R3GAN_V7_s<semente>
#     2:    R3GAN V7, fold 0, semente 1000
#     3, 4: WGAN-GP V3, fold 2, sementes 1000 e 2000    -> Kfold_WGAN_GP_V3_s<semente>
#   1c, convergência do β-VAE V4 (fold 0, 600 épocas, checkpoint extra na 300), LR constante:
#     5: LR 1e-4 -> Kfold_BVAE_V4_lr1e-4_600ep;   6: LR 2e-4 -> Kfold_BVAE_V4_lr2e-4_600ep
# Uso (blocos de 5 em fila): bash scripts/experimentos/fila.sh scripts/experimentos/submit_etapa2_1bc.sh 7
source ~/miniconda3/etc/profile.d/conda.sh
conda activate wgan
cd ~/Desktop/WGAN
mkdir -p outputs/slurm

LR_G=(--set SCHEDULER_G_KWARGS.eta_min=5e-5)
LR_GC=("${LR_G[@]}" --set SCHEDULER_C_KWARGS.eta_min=2e-4)
R3=(--set HIPERPARAMETROS.gamma_final=0.02 "${LR_GC[@]}")
VAE=(--set HIPERPARAMETROS.sigma_decoder='"compartilhado"' --set MAX_EPOCHS=600 --set "CHECKPOINT_EPOCAS=[300]")
case $SLURM_ARRAY_TASK_ID in
  0) MODEL=R3GAN_V7; FOLD=9; S=1000; NOME=Kfold_R3GAN_V7_s$S; SETS=("${R3[@]}") ;;
  1) MODEL=R3GAN_V7; FOLD=9; S=2000; NOME=Kfold_R3GAN_V7_s$S; SETS=("${R3[@]}") ;;
  2) MODEL=R3GAN_V7; FOLD=0; S=1000; NOME=Kfold_R3GAN_V7_s$S; SETS=("${R3[@]}") ;;
  3) MODEL=WGAN_GP_Coord_Mask; FOLD=2; S=1000; NOME=Kfold_WGAN_GP_V3_s$S; SETS=("${LR_GC[@]}") ;;
  4) MODEL=WGAN_GP_Coord_Mask; FOLD=2; S=2000; NOME=Kfold_WGAN_GP_V3_s$S; SETS=("${LR_GC[@]}") ;;
  5) MODEL=BVAE_Coord_Soft_Mask; FOLD=0; LR=1e-4; NOME=Kfold_BVAE_V4_lr${LR}_600ep
     SETS=("${VAE[@]}" --set OPTIMIZER_G_KWARGS.lr=$LR --set SCHEDULER_G_KWARGS.eta_min=$LR) ;;
  6) MODEL=BVAE_Coord_Soft_Mask; FOLD=0; LR=2e-4; NOME=Kfold_BVAE_V4_lr${LR}_600ep
     SETS=("${VAE[@]}" --set OPTIMIZER_G_KWARGS.lr=$LR --set SCHEDULER_G_KWARGS.eta_min=$LR) ;;
esac
[ -n "${S:-}" ] && SETS+=(--set SEED_TREINO=$S)

python -m training.train_kfold --regiao et2_eta2 --target 1 --nome "$NOME" --fold "$FOLD" --model "$MODEL" "${SETS[@]}"
