"""
Configurações que mudam de treino para treino.

Edite este arquivo antes de cada treino. Os valores usados são gravados em
config.json ao lado do checkpoint, de modo que cada modelo salvo carrega consigo
a configuração com que foi treinado.

Apenas os nomes em MAIÚSCULAS são salvos no config.json.

Nome do treino, região e target não ficam aqui: vêm da linha de comando
(--nome, --regiao, --target), para que treinos diferentes possam rodar ao mesmo
tempo no cluster. Eles também são gravados no config.json (TRAIN_NAME, REGIAO,
MIN_ET, MAX_ET, MIN_ETA, MAX_ETA, TARGET, CONTAINER_LH_COL).
"""

from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR

# ---------------------------------------------------------------------------
# Identificação e K-Fold
# ---------------------------------------------------------------------------
SEED = 42
# Semente do treino de cada fold: SEED_TREINO + fold. None (padrão, todos os treinos até 09/12) = SEED.
# A divisão dos folds usa sempre SEED: mudar SEED_TREINO repete o mesmo fold com outra semente.
SEED_TREINO = None
N_FOLDS = 10
TARGET_FOLD = 0       

# ---------------------------------------------------------------------------
# Colunas dos dados
# ---------------------------------------------------------------------------
# Limites de E_T/|eta| vêm do rótulo da região (utils.limites_regiao) e a coluna de
# likelihood do target (utils.coluna_lh).
ET_COL = "TrigEMClusterContainer.et"
ETA_COL = "TrigEMClusterContainer.eta"
RINGS_COL = "TrigEMClusterContainer.ringsE"

# Corte de qualidade (PLANO.md, seção 2, procedimento A), aplicado antes do K-Fold: remove
# eventos com f_cancel = sum(anéis) / sum(|anéis|) < F_CANCEL_MIN (soma instável por
# cancelamento do ruído). Escolhido em 2026-12-07 pela distribuição de f_cancel, antes de
# treinar: no crack remove 201 elétrons (0.58%) e 1 jato; no barril, 121 elétrons (0.05%) e
# nenhum jato. None desliga. O config.json grava também N_REMOVIDOS_F_CANCEL.
F_CANCEL_MIN = 0.3

# ---------------------------------------------------------------------------
# Treino
# ---------------------------------------------------------------------------
MAX_EPOCHS = 300
# Épocas (contadas a partir de 1) com checkpoint extra epoca_<N>.ckpt além do last.ckpt; [] = só o last.ckpt
# (padrão, todos os treinos até 09/12). Teste C da verificação: [300, 400, 500].
CHECKPOINT_EPOCAS = []
BATCH_SIZE = 64
PADRONIZAR = True       # False: treina na energia normalizada (soma = 1), sem z-score (mean=0, std=1)
VAL_BATCH_SIZE = 1024  # Batch usado apenas na validação (sem gradiente)

# ---------------------------------------------------------------------------
# Arquitetura
# ---------------------------------------------------------------------------

MODEL = "WGAN_GP_Base"   # chave de models.MODELOS; baseline 4b: "WGAN_GP_Base", "R3GAN_Base" ou "BVAE_Base"; CoordConv: "*_Coord"
Z_DIM = 100
NUM_CHANNELS_G = 32   # no BVAE: canais do decoder; GeneratorBase usa c, 4c, 4c, 2c (32 = baseline 4b)
NUM_CHANNELS_C = 16   # no BVAE: canais do encoder
# Escala dos pesos da última camada do gerador/decoder logo após init_weights (1.0 = inicialização
# padrão, todos os treinos até a V4). < 1 começa com a saída perto de 0 no espaço padronizado, ou seja,
# cada anel perto da média do treino e a soma do evento perto de 1 (V5 e V1-init; PLANO.md, seção 7).
ESCALA_INIT_SAIDA = 1.0

# ---------------------------------------------------------------------------
# Hiperparâmetros específicos de cada modelo
# ---------------------------------------------------------------------------
# build_model passa HIPERPARAMETROS[MODEL] como kwargs da classe do modelo;
# o config.json grava só a entrada do modelo ativo.
HIPERPARAMETROS = {
    "WGAN_GP":   {"n_critic": 3, "lambda_gp": 10.0},
    "R3GAN":     {"gamma_inicial": 0.05, "gamma_final": 0.005}, 
    # beta sobe linearmente de 0 a beta em warmup_epochs; logvar limitado a [logvar_min, logvar_max];
    # grad_clip: norma máxima do gradiente (None desliga); sigma_decoder: "fixo" (sigma = 1),
    # "compartilhado" ou "por_anel" (sigma do decoder aprendido, sigma-VAE)
    "BVAE":      {"beta": 1.0, "warmup_epochs": 10, "logvar_min": -10.0, "logvar_max": 10.0, "grad_clip": 10.0, "sigma_decoder": "fixo"},
    "WGAN_GP_Base": {"n_critic": 3, "lambda_gp": 10.0, "ema_decay": 0.999},
    "R3GAN_Base":   {"gamma_inicial": 0.05, "gamma_final": 0.005, "ema_decay": 0.999},
    "BVAE_Base":    {"beta": 1.0, "warmup_epochs": 10, "logvar_min": -10.0, "logvar_max": 10.0, "grad_clip": 10.0, "sigma_decoder": "fixo"},
    # CoordConv: os mesmos hiperparâmetros do baseline 4b; só as redes mudam (models/coordconv.py)
    "WGAN_GP_Coord": {"n_critic": 3, "lambda_gp": 10.0, "ema_decay": 0.999},
    "R3GAN_Coord":   {"gamma_inicial": 0.05, "gamma_final": 0.005, "ema_decay": 0.999},
    "BVAE_Coord":    {"beta": 1.0, "warmup_epochs": 10, "logvar_min": -10.0, "logvar_max": 10.0, "grad_clip": 10.0, "sigma_decoder": "fixo"},
    # Soft sobre a v2: os mesmos hiperparâmetros de *_Coord (a v2 vem de --set; ver scripts/experimentos/submit_soft.sh)
    "WGAN_GP_Coord_Soft": {"n_critic": 3, "lambda_gp": 10.0, "ema_decay": 0.999},
    "R3GAN_Coord_Soft":   {"gamma_inicial": 0.05, "gamma_final": 0.005, "ema_decay": 0.999},
    "BVAE_Coord_Soft":    {"beta": 1.0, "warmup_epochs": 10, "logvar_min": -10.0, "logvar_max": 10.0, "grad_clip": 10.0, "sigma_decoder": "fixo"},
    # Máscara de anéis constantes sobre a v2: os mesmos hiperparâmetros de *_Coord (ver scripts/experimentos/submit_mask.sh)
    "WGAN_GP_Coord_Mask": {"n_critic": 3, "lambda_gp": 10.0, "ema_decay": 0.999},
    "R3GAN_Coord_Mask":   {"gamma_inicial": 0.05, "gamma_final": 0.005, "ema_decay": 0.999, "epocas_gamma": None},
    "BVAE_Coord_Mask":    {"beta": 1.0, "warmup_epochs": 10, "logvar_min": -10.0, "logvar_max": 10.0, "grad_clip": 10.0, "sigma_decoder": "fixo"},
    # V4 (Soft + máscara) e V5 (máscara + Soft multiplicativo): os mesmos de *_Coord (ver submit_soft_mask.sh e submit_soft_mult.sh)
    "WGAN_GP_Coord_Soft_Mask": {"n_critic": 3, "lambda_gp": 10.0, "ema_decay": 0.999},
    "R3GAN_Coord_Soft_Mask": {"gamma_inicial": 0.05, "gamma_final": 0.005, "ema_decay": 0.999},
    "BVAE_Coord_Soft_Mask": {"beta": 1.0, "warmup_epochs": 10, "logvar_min": -10.0, "logvar_max": 10.0, "grad_clip": 10.0, "sigma_decoder": "fixo"},
    "WGAN_GP_Coord_SoftMult_Mask": {"n_critic": 3, "lambda_gp": 10.0, "ema_decay": 0.999},
    "R3GAN_Coord_SoftMult_Mask": {"gamma_inicial": 0.05, "gamma_final": 0.005, "ema_decay": 0.999, "epocas_gamma": None},
    "BVAE_Coord_SoftMult_Mask": {"beta": 1.0, "warmup_epochs": 10, "logvar_min": -10.0, "logvar_max": 10.0, "grad_clip": 10.0, "sigma_decoder": "fixo"},
    # 7 cabeças isoladas (V1 + cabeças) e V7 (referência + cabeças): os mesmos de *_Coord (ver submit_multihead.sh e submit_v7.sh)
    "WGAN_GP_multihead": {"n_critic": 3, "lambda_gp": 10.0, "ema_decay": 0.999},
    "R3GAN_multihead":   {"gamma_inicial": 0.05, "gamma_final": 0.005, "ema_decay": 0.999},
    "BVAE_multihead":    {"beta": 1.0, "warmup_epochs": 10, "logvar_min": -10.0, "logvar_max": 10.0, "grad_clip": 10.0, "sigma_decoder": "fixo"},
    "WGAN_GP_V7": {"n_critic": 3, "lambda_gp": 10.0, "ema_decay": 0.999},
    "R3GAN_V7":   {"gamma_inicial": 0.05, "gamma_final": 0.005, "ema_decay": 0.999, "epocas_gamma": None},
    "BVAE_V7":    {"beta": 1.0, "warmup_epochs": 10, "logvar_min": -10.0, "logvar_max": 10.0, "grad_clip": 10.0, "sigma_decoder": "fixo"},
    # Etapa 2 (etapa2.md): os mesmos hiperparâmetros da referência de cada modelo
    "WGAN_GP_V8a": {"n_critic": 3, "lambda_gp": 10.0, "ema_decay": 0.999},
    "WGAN_GP_V8b": {"n_critic": 3, "lambda_gp": 10.0, "ema_decay": 0.999},
    "R3GAN_V8a":   {"gamma_inicial": 0.05, "gamma_final": 0.005, "ema_decay": 0.999, "epocas_gamma": None},
    "R3GAN_V8b":   {"gamma_inicial": 0.05, "gamma_final": 0.005, "ema_decay": 0.999, "epocas_gamma": None},
    "BVAE_V10":    {"beta": 1.0, "warmup_epochs": 10, "logvar_min": -10.0, "logvar_max": 10.0, "grad_clip": 10.0, "sigma_decoder": "fixo"},
    "WGAN_GP_V10": {"n_critic": 3, "lambda_gp": 10.0, "ema_decay": 0.999},
    "R3GAN_V10":   {"gamma_inicial": 0.05, "gamma_final": 0.005, "ema_decay": 0.999, "epocas_gamma": None},
}

# No BVAE só OPTIMIZER_G_* e SCHEDULER_G_* são usados (um otimizador para encoder + decoder).

# ---------------------------------------------------------------------------
# Otimizadores
# ---------------------------------------------------------------------------
# Qualquer classe de torch.optim (Adam, AdamW, RMSprop, SGD, etc.) e seus parâmetros.
OPTIMIZER_G_CLASS = Adam
OPTIMIZER_G_KWARGS = {"lr": 5e-5, "betas": (0.0, 0.9)}

OPTIMIZER_C_CLASS = Adam
OPTIMIZER_C_KWARGS = {"lr": 2e-4, "betas": (0.0, 0.9)}

# ---------------------------------------------------------------------------
# Schedulers
# ---------------------------------------------------------------------------

SCHEDULER_G_CLASS = CosineAnnealingLR
SCHEDULER_G_KWARGS = {"T_max": MAX_EPOCHS, "eta_min": 1e-6}

SCHEDULER_C_CLASS = CosineAnnealingLR
SCHEDULER_C_KWARGS = {"T_max": MAX_EPOCHS, "eta_min": 1e-6}