import argparse
import os
import time
import numpy as np
import config as cfg
from scipy.spatial.distance import pdist, cdist
from scipy.stats import wasserstein_distance
from data_handler import nomr_energy
from analise.kfold import carregar_config_kfold, carregar_reais_kfold, gerar_sinteticos_folds


def compute_wasserstein_all_pairs(data_a: np.ndarray, data_b: np.ndarray = None) -> np.ndarray:
    """
    Distância de Wasserstein-1 (scipy.stats.wasserstein_distance) entre as amostras de todos os pares de eventos.

    Cada evento é tratado como uma amostra 1D de valores (os anéis), e cada par de
    eventos é comparado com a distância de Wasserstein entre as duas amostras.

    - data_b None: pares i < j de data_a, na ordem de pdist (n(n-1)/2 valores).
    - data_b dado: todos os pares (a, b), com a no laço externo (n_a * n_b valores).
    """
    if data_b is None:
        return pdist(data_a, metric=wasserstein_distance).astype(np.float32)
    return cdist(data_a, data_b, metric=wasserstein_distance).astype(np.float32).ravel()


def main(fold: int = 0):
    # ================= CONFIGURAÇÕES ================
    nome_experimento = "Kfold_WGAN_GP_crack_300"
    pasta_kfold = os.path.join(cfg.CHECKPOINTS_DIR, nome_experimento)
    output_dir = os.path.join(cfg.MNT_DIR, "wass_pairs",nome_experimento)
    # ==================================================

    n_folds = carregar_config_kfold(pasta_kfold)["N_FOLDS"]
    if not 0 <= fold < n_folds:
        raise ValueError(f"--fold deve estar entre 0 e {n_folds - 1}, recebido: {fold}")
    if not os.path.isdir(cfg.MNT_DIR):
        raise FileNotFoundError(f"MNT_DIR não encontrado neste nó: {cfg.MNT_DIR}")


    print("Carregando validação do fold...", flush=True)
    rings, particoes = carregar_reais_kfold(pasta_kfold, folds=[fold])
    real_matrix = rings[particoes[0][1]]
    del rings
    print("Gerando sintéticos do fold...", flush=True)
    fake_matrix = gerar_sinteticos_folds(pasta_kfold, [real_matrix.shape[0]], folds=[fold])[0]

    pasta_fold = os.path.join(output_dir, f"fold_{fold:02d}")
    os.makedirs(pasta_fold, exist_ok=True)

    n_soma_negativa = int((fake_matrix.sum(axis=1) < 0).sum())
    fake_matrix = nomr_energy(fake_matrix)
    print(f"\n[Fold {fold:02d}] {real_matrix.shape[0]:,} reais | {fake_matrix.shape[0]:,} sintéticos "
          f"({n_soma_negativa} com soma negativa)", flush=True)

    comparacoes = [
        ("real_vs_real", real_matrix, None),
        ("real_vs_synthetic", fake_matrix, real_matrix),  
        ("synthetic_vs_synthetic", fake_matrix, None),
    ]
    for nome, data_a, data_b in comparacoes:
        distancias = compute_wasserstein_all_pairs(data_a, data_b)
        np.save(os.path.join(pasta_fold, f"{nome}.npy"), distancias)
        print(f"  {nome}: {distancias.size:,} distâncias salvas", flush=True)
        del distancias


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fold", type=int, default=0,
                        help="Fold a calcular (0 a N_FOLDS - 1). Sem este argumento, calcula o fold 0.")
    args = parser.parse_args()

    main(fold=args.fold)
