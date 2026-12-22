#!/bin/bash
#SBATCH --job-name=bvae_combo
#SBATCH --output=outputs/slurm/bvae_combo_%x_%A_%a.out
#SBATCH --error=outputs/slurm/bvae_combo_%x_%A_%a.err
#SBATCH --partition=gpu
#SBATCH --array=0-3

# Segunda rodada do diagnóstico do BVAE (fold 0), todas com sigma aprendido e beta = 1 salvo indicação.
# Referência: Diag_BVAE_sigma_comp (compartilhado, beta 1, lr cosseno 5e-5 -> 1e-6).
#   0: sigma por anel   1: compartilhado + beta 0.5   2: compartilhado + lr constante   3: por anel + lr constante
# Uso: sbatch scripts/submit_bvae_sigma_combos.sh
source ~/miniconda3/etc/profile.d/conda.sh
conda activate wgan
cd ~/Desktop/WGAN
mkdir -p outputs/slurm

case "$SLURM_ARRAY_TASK_ID" in
  0) NOME=Diag_BVAE_sigma_anel;          SETS=(--set HIPERPARAMETROS.sigma_decoder='"por_anel"') ;;
  1) NOME=Diag_BVAE_sigma_comp_beta0p5;  SETS=(--set HIPERPARAMETROS.sigma_decoder='"compartilhado"' --set HIPERPARAMETROS.beta=0.5) ;;
  2) NOME=Diag_BVAE_sigma_comp_lr_const; SETS=(--set HIPERPARAMETROS.sigma_decoder='"compartilhado"' --set SCHEDULER_G_KWARGS.eta_min=5e-5) ;;
  3) NOME=Diag_BVAE_sigma_anel_lr_const; SETS=(--set HIPERPARAMETROS.sigma_decoder='"por_anel"' --set SCHEDULER_G_KWARGS.eta_min=5e-5) ;;
esac

python -m training.train_kfold --regiao et2_eta2 --target 1 --nome "$NOME" --fold 0 --model BVAE_Base "${SETS[@]}"
