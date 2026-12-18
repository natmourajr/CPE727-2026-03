"""
Avaliação de uma região do experimento TSTR: das notas salvas pelo treino à tabela longa.

Uso:
    # A partir da raiz do repositório, depois de todos os folds da região treinados
    python -m TSTR.avaliacao --regiao et2_eta2 --modelo CNN

Repete o evaluate do neuralnet-lightning sobre cada notas_interno_<i>.npz:
  - As notas (logits) passam por sigmoid, como as probabilidades do evaluate deles.
  - Para cada conjunto (validação e teste), o corte de cada ponto de operação é o quantil
    (1 - P_D alvo) das notas do sinal daquele mesmo conjunto.

Saída: outputs/TSTR/<NOME_EXPERIMENTO>/<MODELO>/<regiao>/metricas/folds_long.csv, com uma linha por
(fonte, conjunto, fold_teste, fold_validacao, ponto de operação):
  - fold_teste: fold externo, das GANs; o teste é o val_idx desse fold.
  - fold_validacao: fold interno, cuja partição fez o early stopping.
"""

import argparse
import glob
import os
import re

import numpy as np
import pandas as pd

from TSTR import config as tstr_cfg
from TSTR.metrics import compute_metrics, compute_operating_points
from TSTR.treino import (adicionar_arg_aumentacao, adicionar_arg_modelo, fontes_do_experimento,
                        pasta_do_experimento)

#: teste_sem_copia: o teste sem os eventos com cópia idêntica no treino real (jatos duplicados)
CONJUNTOS = ("validacao", "teste", "teste_sem_copia")

#: Colunas da tabela longa: as LONG_COLUMNS do neuralnet-lightning mais fonte, conjunto e os
#: dois níveis de fold.
COLUNAS_LONGAS = [
    "model", "fonte", "conjunto", "et_bin", "eta_bin", "fold_teste", "fold_validacao",
    "operating_point", "target_pd", "threshold", "pd", "fa", "sp", "auc_roc", "auc_pr",
    "n_signal", "n_background",
]


def bins_da_regiao(regiao: str) -> tuple:
    """'et2_eta0' -> (2, 0), o mesmo rótulo do neuralnet-lightning."""
    encontrado = re.fullmatch(r"et(\d+)_eta(\d+)", regiao)
    if encontrado is None:
        raise ValueError(f"Região {regiao!r} fora do formato et<i>_eta<j>.")
    return int(encontrado.group(1)), int(encontrado.group(2))


def sigmoid(logits: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-logits))


def linhas_das_notas(caminho: str, base: dict) -> list:
    """Linhas da tabela longa de um notas_interno_<i>.npz, nos dois conjuntos."""
    notas = np.load(caminho)
    linhas = []
    for conjunto in CONJUNTOS:
        base_conjunto = "teste" if conjunto == "teste_sem_copia" else conjunto
        usar = notas["teste_sem_copia"] if conjunto == "teste_sem_copia" else slice(None)
        y_true = notas[f"{base_conjunto}_y"][usar]
        y_prob = sigmoid(notas[f"{base_conjunto}_logits"].astype(np.float64))[usar]
        metricas = compute_metrics(y_true, y_prob)
        for ponto in compute_operating_points(y_true, y_prob, tstr_cfg.PONTOS_OPERACAO):
            linhas.append({**base, "conjunto": conjunto, **ponto, **metricas})
    return linhas


def main(regiao: str) -> None:
    et_bin, eta_bin = bins_da_regiao(regiao)
    pasta_regiao = os.path.join(pasta_do_experimento(), regiao)

    pastas_fold = sorted(glob.glob(os.path.join(pasta_regiao, "fold_*")))
    if not pastas_fold:
        raise FileNotFoundError(f"Nenhum fold treinado em {pasta_regiao}. Rode TSTR.treino antes.")

    linhas = []
    for pasta_fold in pastas_fold:
        fold_teste = int(os.path.basename(pasta_fold).split("_")[1])
        for fonte in fontes_do_experimento():
            arquivos = sorted(glob.glob(os.path.join(pasta_fold, fonte, "notas_interno_*.npz")))
            if len(arquivos) != tstr_cfg.N_FOLDS_INTERNOS:
                print(f"  Aviso: fold {fold_teste:02d} | {fonte} tem {len(arquivos)} de "
                      f"{tstr_cfg.N_FOLDS_INTERNOS} folds internos.")
            for caminho in arquivos:
                fold_validacao = int(re.search(r"notas_interno_(\d+)\.npz$", caminho).group(1))
                base = {
                    "model": tstr_cfg.MODELO, "fonte": fonte, "et_bin": et_bin, "eta_bin": eta_bin,
                    "fold_teste": fold_teste, "fold_validacao": fold_validacao,
                }
                linhas.extend(linhas_das_notas(caminho, base))

    tabela = pd.DataFrame(linhas)[COLUNAS_LONGAS]
    pasta_metricas = os.path.join(pasta_regiao, "metricas")
    os.makedirs(pasta_metricas, exist_ok=True)
    caminho_saida = os.path.join(pasta_metricas, "folds_long.csv")
    tabela.to_csv(caminho_saida, index=False)

    print(f"Região {regiao}: {len(pastas_fold)} folds externos, {len(tabela)} linhas → {caminho_saida}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--regiao", required=True, help="Chave de REGIOES em TSTR/config.py, ex.: et2_eta2.")
    adicionar_arg_modelo(parser)
    adicionar_arg_aumentacao(parser)
    args = parser.parse_args()
    tstr_cfg.MODELO = args.modelo
    tstr_cfg.AUMENTACAO = args.aumentacao

    main(regiao=args.regiao)
