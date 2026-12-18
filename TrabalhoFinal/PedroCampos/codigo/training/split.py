"""
Divisões K-Fold (sklearn) usadas no treino da GAN e dos classificadores.

1. kfold_gan: divide todos os eventos em N_FOLDS partes (KFold, shuffle, SEED). A parte
   `fold` é a validação da GAN (10%) e as demais formam o treino (90%).
2. kfold_classificadores: pega o treino da GAN e o divide de novo em `n_folds` partes
   (9 por padrão). Cada parte é a validação de uma flutuação do classificador e as
   outras são o treino; `n_flutuacoes` limita quantas são devolvidas.
"""
import numpy as np
from sklearn.model_selection import KFold


def kfold_gan(n_samples: int, n_folds: int, seed: int, fold: int):
    """Retorna (treino_idx, val_idx) do fold `fold` da GAN."""
    if not 0 <= fold < n_folds:
        raise ValueError(f"fold deve estar entre 0 e {n_folds - 1}, recebido: {fold}")
    kf = KFold(n_splits=n_folds, shuffle=True, random_state=seed)
    treino_idx, val_idx = list(kf.split(np.arange(n_samples)))[fold]
    return treino_idx, val_idx


def kfold_classificadores(treino_gan_idx: np.ndarray, seed: int, n_folds: int = 9, n_flutuacoes: int = None):
    """
    Divide o treino da GAN em `n_folds` partes. Retorna uma lista de (treino_idx, val_idx)
    com os primeiros `n_flutuacoes` folds (None = todos), em índices do conjunto original.
    """
    treino_gan_idx = np.asarray(treino_gan_idx)
    n_flutuacoes = n_folds if n_flutuacoes is None else n_flutuacoes
    if not 1 <= n_flutuacoes <= n_folds:
        raise ValueError(f"n_flutuacoes deve estar entre 1 e {n_folds}, recebido: {n_flutuacoes}")
    kf = KFold(n_splits=n_folds, shuffle=True, random_state=seed)
    divisoes = kf.split(treino_gan_idx)
    return [(treino_gan_idx[tr], treino_gan_idx[val])
            for _, (tr, val) in zip(range(n_flutuacoes), divisoes)]
