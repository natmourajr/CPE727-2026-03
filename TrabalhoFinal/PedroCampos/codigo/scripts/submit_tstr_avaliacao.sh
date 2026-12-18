#!/bin/bash
#SBATCH --job-name=tstr_aval
#SBATCH --output=outputs/slurm/tstr_aval_%j.out
#SBATCH --error=outputs/slurm/tstr_aval_%j.err
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G

# Tabela longa e tabelão do TSTR, depois de todos os folds treinados.
# Uso: sbatch [--dependency=afterok:<job do treino>] scripts/submit_tstr_avaliacao.sh et2_eta2 CNN
set -e
REGIAO="${1:?Informe a região, ex.: et2_eta2}"
MODELO="${2:-MLP}"
EXTRA="${3:-}"   # --aumentacao: só a tabela longa (folds_long.csv); a figura sai de artigo/imagens_artigo.py (item 7)

source ~/miniconda3/etc/profile.d/conda.sh
conda activate wgan
cd ~/Desktop/WGAN

python -m TSTR.avaliacao --regiao "$REGIAO" --modelo "$MODELO" $EXTRA
if [ -z "$EXTRA" ]; then
    python -m TSTR.report --modelo "$MODELO"
fi
