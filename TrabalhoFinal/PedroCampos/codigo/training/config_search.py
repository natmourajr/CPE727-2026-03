"""
Configurações da busca de hiperparâmetros (training/arch_search.py).

Ficam separadas de training/config.py porque esse arquivo é gravado em config.json
junto de cada checkpoint, e estas só valem para a busca.

A configuração de cada trial é a de training/config.py com duas camadas por cima:
  1. Modelo, região e target definidos aqui (montados por run_config.montar_config,
     como nos treinos; a coluna de likelihood sai do target).
  2. Os valores sorteados de ESPACO_BUSCA.
Épocas, batch, semente, N_FOLDS, Z_DIM, schedulers etc. continuam vindo de
training/config.py.
"""

import os

import config as cfg

# ---------------------------------------------------------------------------
# Estudo
# ---------------------------------------------------------------------------
STUDY_NAME = "busca_R3GAN_crack_target1"
N_TRIALS = 15          # trials concluídos (COMPLETE ou FAIL) antes de a busca parar
MAX_TENTATIVAS = 3     # quantas vezes um trial é submetido antes de ser marcado como FAIL
SAIDA_DIR = os.path.join(cfg.MNT_DIR, "arch_search", STUDY_NAME)

# ---------------------------------------------------------------------------
# Execução
# ---------------------------------------------------------------------------
N_PARALELO = 10        # SLURM: folds de um trial rodando ao mesmo tempo (o %N do --array)
N_PROCESSOS = 10       # --local (CPU Large): processos em paralelo, um fold por processo
THREADS_POR_PROCESSO = 4  # --local: torch.set_num_threads em cada processo

# ---------------------------------------------------------------------------
# Modelo, região e target (sobrescrevem training/config.py)
# ---------------------------------------------------------------------------
MODEL = "R3GAN"   # chave de models.MODELOS
REGIAO = "et2_eta2"    # rótulo et<i>_eta<j> (utils.limites_regiao): 30-40 GeV, crack
TARGET = 1             # 1: elétrons (lhtight); 0: jets (falham no lhvloose)

# ---------------------------------------------------------------------------
# Espaço de busca
# ---------------------------------------------------------------------------
# As chaves têm os mesmos nomes de training/config.py. Cada folha é:
#   - uma lista de valores fixos              -> trial.suggest_categorical
#   - {"low", "high"} (+ "log" ou "step")     -> trial.suggest_int se low e high forem
#                                                 inteiros, senão trial.suggest_float
# Um dicionário sem "low"/"high" é um nível de aninhamento (ex.: OPTIMIZER_G_KWARGS).
# HIPERPARAMETROS se refere direto aos kwargs de MODEL (sem a chave do modelo).
# O que não aparece aqui fica com o valor de training/config.py.
ESPACO_BUSCA = {
    "NUM_CHANNELS_G": [8, 16, 32],
    "NUM_CHANNELS_C": [8, 16, 32],
    "OPTIMIZER_G_KWARGS": {"lr": {"low": 5e-5, "high": 1e-3, "log": True}},
    "OPTIMIZER_C_KWARGS": {"lr": {"low": 5e-5, "high": 1e-3, "log": True}},
    "HIPERPARAMETROS": {
        "gamma_inicial": {"low": 0.01, "high": 0.5, "log": True},
    },
}
