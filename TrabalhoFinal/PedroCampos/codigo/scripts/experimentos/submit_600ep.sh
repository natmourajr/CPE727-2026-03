#!/bin/bash
#SBATCH --job-name=ep600
#SBATCH --output=outputs/slurm/kfold_%x_%A_fold%a.out
#SBATCH --error=outputs/slurm/kfold_%x_%A_fold%a.err
#SBATCH --partition=gpu
#SBATCH --array=0-3%4

# Teste C da verificação (verificação.md, 09/12): fold 0, 600 épocas, checkpoints extras nas épocas 300, 400 e 500
# (o last.ckpt é a 600). Mesma configuração da versão; na R3GAN o gamma chega em gamma_final na época 300
# e fica constante (epocas_gamma = 300), então as primeiras 300 épocas seguem o treino de 300.
# Índice do array: 0 WGAN-GP V3, 1 R3GAN V3, 2 R3GAN V7, 3 β-VAE V4. Pastas Kfold_<MODELO>_<versão>_600ep.
# Uso (em fila, no máximo 5 GPUs): sbatch [--dependency=afterany:<job anterior>] scripts/experimentos/submit_600ep.sh
source ~/miniconda3/etc/profile.d/conda.sh
conda activate wgan
cd ~/Desktop/WGAN
mkdir -p outputs/slurm

EP=(--set MAX_EPOCHS=600 --set "CHECKPOINT_EPOCAS=[300,400,500]")
LR_G=(--set SCHEDULER_G_KWARGS.eta_min=5e-5)
LR_GC=("${LR_G[@]}" --set SCHEDULER_C_KWARGS.eta_min=2e-4)
R3=(--set HIPERPARAMETROS.gamma_final=0.02 --set HIPERPARAMETROS.epocas_gamma=300 "${LR_GC[@]}")
case $SLURM_ARRAY_TASK_ID in
  0) MODEL=WGAN_GP_Coord_Mask; NOME=Kfold_WGAN_GP_V3_600ep; SETS=("${LR_GC[@]}") ;;
  1) MODEL=R3GAN_Coord_Mask;   NOME=Kfold_R3GAN_V3_600ep;   SETS=("${R3[@]}") ;;
  2) MODEL=R3GAN_V7;           NOME=Kfold_R3GAN_V7_600ep;   SETS=("${R3[@]}") ;;
  3) MODEL=BVAE_Coord_Soft_Mask; NOME=Kfold_BVAE_V4_600ep;  SETS=(--set HIPERPARAMETROS.sigma_decoder='"compartilhado"' "${LR_G[@]}") ;;
esac

python -m training.train_kfold --regiao et2_eta2 --target 1 --nome "$NOME" --fold 0 --model "$MODEL" "${EP[@]}" "${SETS[@]}"
