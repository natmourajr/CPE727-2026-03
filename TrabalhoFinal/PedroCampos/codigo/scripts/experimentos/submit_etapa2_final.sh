#!/bin/bash
#SBATCH --job-name=e2_final
#SBATCH --output=outputs/slurm/kfold_%x_%A_fold%a.out
#SBATCH --error=outputs/slurm/kfold_%x_%A_fold%a.err
#SBATCH --partition=gpu
#SBATCH --array=0-29%5

# Etapa 2, Fase 3 (etapa2.md; D2 aprovada em 11/12): treinos finais, 10 folds, 600 épocas, checkpoints extras na 300.
# Índice = 10 * modelo + fold:
#   0-9   WGAN-GP V5 (V3 + Soft multiplicativo, ESCALA_INIT_SAIDA = 0.1), LR fixa G 5e-5, C 2e-4
#   10-19 R3GAN V5, LR fixa, gamma_final 0.02 alcançado na época 300 e constante depois (epocas_gamma = 300)
#   20-29 β-VAE V4 (V3 + Soft aditivo), σ compartilhado, LR constante 2e-4 (Fase 1c)
# Pastas Kfold_<MODELO>_final.
# Uso (blocos de 5 em fila): bash scripts/experimentos/fila.sh scripts/experimentos/submit_etapa2_final.sh 30
source ~/miniconda3/etc/profile.d/conda.sh
conda activate wgan
cd ~/Desktop/WGAN
mkdir -p outputs/slurm

FOLD=$((SLURM_ARRAY_TASK_ID % 10))
EP=(--set MAX_EPOCHS=600 --set "CHECKPOINT_EPOCAS=[300]")
GC=(--set ESCALA_INIT_SAIDA=0.1 --set SCHEDULER_G_KWARGS.eta_min=5e-5 --set SCHEDULER_C_KWARGS.eta_min=2e-4)
case $((SLURM_ARRAY_TASK_ID / 10)) in
  0) MODEL=WGAN_GP_Coord_SoftMult_Mask; NOME=Kfold_WGAN_GP_final; SETS=("${GC[@]}") ;;
  1) MODEL=R3GAN_Coord_SoftMult_Mask;   NOME=Kfold_R3GAN_final
     SETS=("${GC[@]}" --set HIPERPARAMETROS.gamma_final=0.02 --set HIPERPARAMETROS.epocas_gamma=300) ;;
  2) MODEL=BVAE_Coord_Soft_Mask;        NOME=Kfold_BVAE_final
     SETS=(--set HIPERPARAMETROS.sigma_decoder='"compartilhado"' --set OPTIMIZER_G_KWARGS.lr=2e-4 --set SCHEDULER_G_KWARGS.eta_min=2e-4) ;;
esac

python -m training.train_kfold --regiao et2_eta2 --target 1 --nome "$NOME" --fold "$FOLD" --model "$MODEL" "${EP[@]}" "${SETS[@]}"
