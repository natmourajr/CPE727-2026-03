#!/bin/bash
#SBATCH --job-name=kfold
#SBATCH --output=outputs/slurm/kfold_%x_%A_fold%a.out
#SBATCH --error=outputs/slurm/kfold_%x_%A_fold%a.err
#SBATCH --partition=gpu
#SBATCH --array=0-9%2

# Um job por fold. O intervalo de --array deve cobrir 0 a N_FOLDS - 1 de training/config.py.
# Argumentos: região (et<i>_eta<j>), target (0 jets, 1 elétrons), nome do treino e, opcional,
# o modelo (chave de models.MODELOS; sem ele vale MODEL de training/config.py lido quando o job roda).
# Uso:
#   sbatch scripts/submit_kfold_array.sh et2_eta2 1 Kfold_R3GAN_crack_el
#   sbatch scripts/submit_kfold_array.sh et2_eta2 1 Kfold_R3GAN_Base_crack_el R3GAN_Base
#   sbatch scripts/submit_kfold_array.sh et2_eta2 1 Kfold_X R3GAN_Coord --set SCHEDULER_G_KWARGS.eta_min=5e-5   # com override
#   sbatch --array=3,7 scripts/submit_kfold_array.sh et2_eta2 1 Kfold_R3GAN_crack_el    # apenas os folds 3 e 7
#   sbatch --job-name=crack_jets scripts/submit_kfold_array.sh et2_eta2 0 Kfold_R3GAN_crack_jets
#                                                       # --job-name dá nome aos logs (%x)

REGIAO="${1:?Informe a região, ex.: et2_eta2}"
TARGET="${2:?Informe o target (0 ou 1)}"
NOME="${3:?Informe o nome do treino}"
MODEL="${4:-}"
EXTRA=("${@:5}")   # opcional: --set CHAVE=JSON ... (sobrescreve configurações; ver training/run_config.py)

source ~/miniconda3/etc/profile.d/conda.sh
conda activate wgan

cd ~/Desktop/WGAN
mkdir -p outputs/slurm

python -m training.train_kfold --regiao "$REGIAO" --target "$TARGET" --nome "$NOME" --fold "$SLURM_ARRAY_TASK_ID" \
    ${MODEL:+--model "$MODEL"} "${EXTRA[@]}"
