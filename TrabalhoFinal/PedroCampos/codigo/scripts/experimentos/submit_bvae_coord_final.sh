#!/bin/bash
#SBATCH --job-name=bvae_coord
#SBATCH --output=outputs/slurm/kfold_%x_%A_fold%a.out
#SBATCH --error=outputs/slurm/kfold_%x_%A_fold%a.err
#SBATCH --partition=gpu
#SBATCH --array=0-9%5

# K-fold completo do BVAE_Coord com sigma compartilhado e lr constante (5e-5), elétrons, et2_eta2.
# Configuração escolhida no diagnóstico (notebooks/Diagnostico_BVAE_estagnacao.ipynb).
# Uso: sbatch scripts/submit_bvae_coord_final.sh
source ~/miniconda3/etc/profile.d/conda.sh
conda activate wgan
cd ~/Desktop/WGAN
mkdir -p outputs/slurm

python -m training.train_kfold --regiao et2_eta2 --target 1 --nome Kfold_BVAE_Coord_crack_el \
    --fold "$SLURM_ARRAY_TASK_ID" --model BVAE_Coord \
    --set HIPERPARAMETROS.sigma_decoder='"compartilhado"' \
    --set SCHEDULER_G_KWARGS.eta_min=5e-5
