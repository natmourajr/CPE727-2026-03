#!/bin/bash
#SBATCH --job-name=final_v5
#SBATCH --output=outputs/slurm/kfold_%x_%A_fold%a.out
#SBATCH --error=outputs/slurm/kfold_%x_%A_fold%a.err
#SBATCH --partition=gpu
#SBATCH --array=0-39%5

# Versões finais, V5 nos três modelos (decisão de 14/12): β-VAE V5 nos elétrons e os três modelos nos jatos do crack.
# 10 folds, 600 épocas, checkpoint extra na 300; mesma receita de submit_etapa2_final.sh.
# Índice = 10 * caso + fold:
#   0-9   β-VAE V5, elétrons -> Kfold_BVAE_V5_final (a Kfold_BVAE_final é a V4)
#   10-19 WGAN-GP V5, jatos  -> Kfold_WGAN_GP_jatos_final
#   20-29 R3GAN V5, jatos    -> Kfold_R3GAN_jatos_final
#   30-39 β-VAE V5, jatos    -> Kfold_BVAE_jatos_final
# Uso (blocos de 5 em fila): bash scripts/experimentos/fila.sh scripts/experimentos/submit_final_v5_jatos.sh 40
source ~/miniconda3/etc/profile.d/conda.sh
conda activate wgan
cd ~/Desktop/WGAN
mkdir -p outputs/slurm

FOLD=$((SLURM_ARRAY_TASK_ID % 10))
EP=(--set MAX_EPOCHS=600 --set "CHECKPOINT_EPOCAS=[300]" --set ESCALA_INIT_SAIDA=0.1)
GC=(--set SCHEDULER_G_KWARGS.eta_min=5e-5 --set SCHEDULER_C_KWARGS.eta_min=2e-4)
VAE=(--set HIPERPARAMETROS.sigma_decoder='"compartilhado"' --set OPTIMIZER_G_KWARGS.lr=2e-4 --set SCHEDULER_G_KWARGS.eta_min=2e-4)
case $((SLURM_ARRAY_TASK_ID / 10)) in
  0) TARGET=1; MODEL=BVAE_Coord_SoftMult_Mask;    NOME=Kfold_BVAE_V5_final;       SETS=("${VAE[@]}") ;;
  1) TARGET=0; MODEL=WGAN_GP_Coord_SoftMult_Mask; NOME=Kfold_WGAN_GP_jatos_final; SETS=("${GC[@]}") ;;
  2) TARGET=0; MODEL=R3GAN_Coord_SoftMult_Mask;   NOME=Kfold_R3GAN_jatos_final
     SETS=("${GC[@]}" --set HIPERPARAMETROS.gamma_final=0.02 --set HIPERPARAMETROS.epocas_gamma=300) ;;
  3) TARGET=0; MODEL=BVAE_Coord_SoftMult_Mask;    NOME=Kfold_BVAE_jatos_final;    SETS=("${VAE[@]}") ;;
esac

python -m training.train_kfold --regiao et2_eta2 --target "$TARGET" --nome "$NOME" --fold "$FOLD" --model "$MODEL" "${EP[@]}" "${SETS[@]}"
