import os

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
OUTPUTS_DIR = os.path.join(PROJECT_ROOT, "outputs")
CHECKPOINTS_DIR = os.path.join(OUTPUTS_DIR, "checkpoints")
METRICS_DIR = os.path.join(OUTPUTS_DIR, "metrics")
SLURM_DIR = os.path.join(OUTPUTS_DIR, "slurm")
# Armazenamento compartilhado para saídas grandes (ex.: distâncias entre pares)
MNT_DIR = "/mnt/shared/storage03/projects/cern/data/pedro.campos"

DATA_PATH = "/home/pedro.campos/Desktop/DADOS/RINGER-NO-RESTRICT/"
BASE_OUTPUT_DIR = os.path.join(OUTPUTS_DIR, "optuna", "results")
LOGS_DIR = os.path.join(OUTPUTS_DIR, "optuna", "logs")

