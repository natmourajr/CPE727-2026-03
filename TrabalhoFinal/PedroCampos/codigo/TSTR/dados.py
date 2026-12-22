"""
Conjuntos de um fold do experimento TSTR.

Uso:
    conjuntos = montar_fold(regiao="et2_eta2", fold=3)
    X_treino, y_treino = conjuntos["treino"]["WGAN_GP"]   # ou "real"

Cada fonte de treino (a real e as sintéticas) é depois repartida pelo k-fold interno de
TSTR/treino.py; aqui só se separa o que a GAN do fold viu (treino) do que não viu (teste).

Os reais vêm na escala de energia normalizada (norm1). Os sintéticos vêm desnormalizados,
na mesma escala, sem passar novamente por nomr_energy.
"""

import os

import numpy as np

import config as cfg
from analise.kfold import carregar_config_kfold, carregar_reais_kfold
from artigo.avaliar import gerar
from TSTR import config as tstr_cfg

CHAVES_COMUNS = ("N_FOLDS", "SEED", "F_CANCEL_MIN", "MIN_ET", "MAX_ET", "MIN_ETA", "MAX_ETA")


def pastas_da_regiao(regiao: str) -> dict:
    """{fonte: {target: caminho}} da região; exige todas as fontes sintéticas da configuração."""
    if regiao not in tstr_cfg.REGIOES:
        raise ValueError(f"Região {regiao!r} não está em REGIOES. Opções: {list(tstr_cfg.REGIOES)}")
    return {fonte: {t: os.path.join(cfg.CHECKPOINTS_DIR, tstr_cfg.REGIOES[regiao][fonte][f"TARGET_{t}"]) for t in (1, 0)}
            for fonte in tstr_cfg.FONTES_SINTETICAS}


def validar_configs(pastas: dict) -> int:
    """Exige o TARGET correto em cada pasta e a mesma divisão, corte e região em todas. Retorna N_FOLDS."""
    referencia = None
    for fonte, por_target in pastas.items():
        for target, pasta in por_target.items():
            c = carregar_config_kfold(pasta)
            if c.get("TARGET") != target:
                raise ValueError(f"{pasta} ({fonte}) tem TARGET={c.get('TARGET')}, esperado {target}.")
            comuns = {k: c.get(k) for k in CHAVES_COMUNS}
            referencia = referencia or comuns
            if comuns != referencia:
                raise ValueError(f"{pasta} difere das outras pastas: {comuns} != {referencia}.")
    return referencia["N_FOLDS"]


def juntar_classes(sinal: np.ndarray, ruido: np.ndarray) -> tuple:
    """Junta as duas classes. Retorna (X, y), com y = 1 para sinal e y = 0 para ruído."""
    X = np.concatenate([sinal, ruido]).astype(np.float32)
    y = np.concatenate([np.ones(sinal.shape[0]), np.zeros(ruido.shape[0])]).astype(np.float32)
    return X, y


def sem_copia(teste: np.ndarray, treino: np.ndarray) -> np.ndarray:
    """Máscara dos eventos do teste sem cópia idêntica no treino; de cópias dentro do teste, só a primeira.

    ~73% dos jatos de validação do crack têm cópia no treino (PLANO.md, seção 2)."""
    vistos = {linha.tobytes() for linha in treino}
    mascara = np.zeros(len(teste), dtype=bool)
    for i, linha in enumerate(teste):
        chave = linha.tobytes()
        if chave not in vistos:
            mascara[i] = True
            vistos.add(chave)
    return mascara


def semente_z(fold: int, target: int) -> int:
    """Semente de z por (fold, classe): elétrons e jatos não saem do mesmo ruído. Igual em todos os modelos."""
    return tstr_cfg.SEED * 1000 + fold * 10 + target


def montar_fold(regiao: str, fold: int) -> dict:
    """
    Monta os conjuntos de um fold externo (fold das GANs) de uma região, cada um como (X, y):

    - treino: {fonte: (X, y)}. "real" são os reais de treino das GANs daquele fold; cada fonte
      sintética tem tantos eventos de cada classe quanto os reais, gerados pelos modelos daquele fold.
    - teste: união dos val_idx das duas classes, não usados pelas GANs nem pelas MLPs.
    - teste_sem_copia: máscara sobre o teste, sem os eventos com cópia idêntica no treino.
    """
    pastas = pastas_da_regiao(regiao)
    n_folds = validar_configs(pastas)
    if not 0 <= fold < n_folds:
        raise ValueError(f"fold deve estar entre 0 e {n_folds - 1}, recebido: {fold}")

    real, teste, mascara = {}, {}, {}
    qualquer = next(iter(pastas.values()))  # mesma divisão em todas (validar_configs)
    for t in (1, 0):
        rings, [(treino_idx, val_idx)] = carregar_reais_kfold(qualquer[t], folds=[fold])
        real[t], teste[t] = rings[treino_idx], rings[val_idx]
        mascara[t] = sem_copia(teste[t], real[t])

    treino, cache = {"real": juntar_classes(real[1], real[0])}, {}
    for fonte, amostragem in tstr_cfg.FONTES_SINTETICAS.items():
        for t in (1, 0):
            if pastas[fonte][t] not in cache:  # as duas amostragens do β-VAE saem da mesma geração
                cache[pastas[fonte][t]] = gerar(pastas[fonte][t], fold, len(real[t]), seed_z=semente_z(fold, t))[0]
        treino[fonte] = juntar_classes(*(cache[pastas[fonte][t]][amostragem] for t in (1, 0)))

    return {"treino": treino, "teste": juntar_classes(teste[1], teste[0]),
            "teste_sem_copia": np.concatenate([mascara[1], mascara[0]])}
