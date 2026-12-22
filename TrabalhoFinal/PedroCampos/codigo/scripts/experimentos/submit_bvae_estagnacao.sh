#!/bin/bash
#SBATCH --job-name=bvae_estag
#SBATCH --output=outputs/slurm/bvae_estag_%x_%A_%a.out
#SBATCH --error=outputs/slurm/bvae_estag_%x_%A_%a.err
#SBATCH --partition=gpu
#SBATCH --array=0-3

# Diagnóstico da estagnação do BVAE depois de beta = 1: fold 0, uma variante por tarefa,
# cada uma mudando só um fator em relação ao baseline Kfold_BVAE_Base_crack_el_corte (sigma fixo,
# beta 1, warmup 10, lr cosseno 5e-5 -> 1e-6).
#   0: sigma_decoder compartilhado   1: beta 0.5   2: warmup 100 épocas   3: lr constante 5e-5
# Uso: sbatch scripts/submit_bvae_estagnacao.sh
source ~/miniconda3/etc/profile.d/conda.sh
conda activate wgan
cd ~/Desktop/WGAN
mkdir -p outputs/slurm

case "$SLURM_ARRAY_TASK_ID" in
  0) NOME=Diag_BVAE_sigma_comp; SETS=(--set HIPERPARAMETROS.sigma_decoder='"compartilhado"') ;;
  1) NOME=Diag_BVAE_beta0p5;    SETS=(--set HIPERPARAMETROS.beta=0.5) ;;
  2) NOME=Diag_BVAE_warmup100;  SETS=(--set HIPERPARAMETROS.warmup_epochs=100) ;;
  3) NOME=Diag_BVAE_lr_const;   SETS=(--set SCHEDULER_G_KWARGS.eta_min=5e-5) ;;
esac

python -m training.train_kfold --regiao et2_eta2 --target 1 --nome "$NOME" --fold 0 --model BVAE_Base "${SETS[@]}"
