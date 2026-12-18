"""
Configurações do experimento TSTR (Train on Synthetic, Test on Real).

Edite este arquivo antes de cada experimento. Os valores usados são gravados em
config.json, na pasta do experimento.

Apenas os nomes em MAIÚSCULAS são salvos no config.json.
"""

# ---------------------------------------------------------------------------
# Identificação
# ---------------------------------------------------------------------------
NOME_EXPERIMENTO = "TSTR_crack_V5"

# ---------------------------------------------------------------------------
# Regiões e modelos generativos
# ---------------------------------------------------------------------------
# Fontes sintéticas: nome -> amostragem de artigo/avaliar.gerar ("gan" nas GANs;
# "completa", a oficial, ou "media" no β-VAE). A fonte "real" entra sempre, uma vez só.
FONTES_SINTETICAS = {
    "WGAN_GP": "gan",
    "R3GAN": "gan",
    "BVAE": "completa",
    "BVAE_media": "media",
}
# Aumentação (--aumentacao): fonte aumentada -> fonte sintética somada aos reais, na proporção 1:1. Os
# sintéticos entram só no treino de cada fold interno; a validação interna (early stopping e escolha da
# inicialização) usa só reais. Grava em outputs/TSTR/<NOME_EXPERIMENTO>_aumentacao/.
AUMENTACAO = False
FONTES_AUMENTADAS = {"real+R3GAN": "R3GAN", "real+WGAN_GP": "WGAN_GP"}

# Região (rótulo do neuralnet-lightning, et<i>_eta<j>) -> fonte -> pastas k-fold de cada classe, em
# outputs/checkpoints/. A região a treinar é escolhida com --regiao. Todas as pastas de uma classe
# precisam ter a mesma divisão dos folds.
REGIOES = {
    "et2_eta2": {  # 30-40 GeV, crack
        "WGAN_GP": {"TARGET_1": "Kfold_WGAN_GP_final", "TARGET_0": "Kfold_WGAN_GP_jatos_final"},
        "R3GAN": {"TARGET_1": "Kfold_R3GAN_final", "TARGET_0": "Kfold_R3GAN_jatos_final"},
        "BVAE": {"TARGET_1": "Kfold_BVAE_V5_final", "TARGET_0": "Kfold_BVAE_jatos_final"},
        "BVAE_media": {"TARGET_1": "Kfold_BVAE_V5_final", "TARGET_0": "Kfold_BVAE_jatos_final"},
    },
}

# ---------------------------------------------------------------------------
# Classificador
# ---------------------------------------------------------------------------
# Chave de TSTR.models.MODELOS ("MLP" ou "CNN"); padrão de --modelo em treino, avaliacao e report.
# Cada classificador grava em outputs/TSTR/<NOME_EXPERIMENTO>/<MODELO>/.
MODELO = "MLP"

# ---------------------------------------------------------------------------
# Validação cruzada interna (procedimento do neuralnet-lightning)
# ---------------------------------------------------------------------------
# Dentro de cada fold da GAN, cada fonte (real e sintética) passa por um StratifiedKFold
N_FOLDS_INTERNOS = 5
# Inicializações por fold interno; só a de maior val_sp é usada na avaliação
N_INITS = 5
# Semente da partição interna; os pesos usam SEED, fold externo, fold interno e init
SEED = 42

# ---------------------------------------------------------------------------
# Treino da MLP
# ---------------------------------------------------------------------------
MAX_EPOCHS = 5000
BATCH_SIZE = 1024
LEARNING_RATE = 0.001
PATIENCE = 50  # Épocas sem melhora no val_sp antes de parar

# ---------------------------------------------------------------------------
# Avaliação
# ---------------------------------------------------------------------------
# P_D alvo de cada ponto de operação
PONTOS_OPERACAO = {
    "tight": 0.90,
    "medium": 0.95,
    "loose": 0.99,
}
