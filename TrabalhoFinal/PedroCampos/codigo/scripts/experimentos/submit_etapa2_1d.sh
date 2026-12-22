#!/bin/bash
#SBATCH --job-name=e2_1d
#SBATCH --output=outputs/slurm/kfold_%x_%A_fold%a.out
#SBATCH --error=outputs/slurm/kfold_%x_%A_fold%a.err
#SBATCH --partition=gpu
#SBATCH --array=0-9%5

# Etapa 2, Fase 1d (etapa2.md): β-VAE zero-inflated (V10-VAE) sobre a V3 do β-VAE, 10 folds, 300 épocas.
# Otimização da V3/V4 do β-VAE: σ do decoder compartilhado, LR constante 5e-5. Pasta Kfold_BVAE_V10.
# Uso (blocos de 5 em fila): bash scripts/experimentos/fila.sh scripts/experimentos/submit_etapa2_1d.sh 10 [job anterior]
source ~/miniconda3/etc/profile.d/conda.sh
conda activate wgan
cd ~/Desktop/WGAN
mkdir -p outputs/slurm

MODEL=BVAE_V10
python -m training.train_kfold --regiao et2_eta2 --target 1 --nome Kfold_$MODEL --fold "$SLURM_ARRAY_TASK_ID" --model "$MODEL" \
    --set HIPERPARAMETROS.sigma_decoder='"compartilhado"' --set SCHEDULER_G_KWARGS.eta_min=5e-5
