"""
Treino dos classificadores (MLP ou CNN) de um fold externo (fold das GANs) do experimento TSTR.

Uso:
    # A partir da raiz do repositório
    python -m TSTR.treino --regiao et2_eta2 --fold 3 --modelo CNN
    python -m TSTR.treino --regiao et2_eta2 --fold 3 --modelo CNN --aumentacao   # real + sintético

Para cada fonte de dados (a real e cada modelo de FONTES_SINTETICAS), repete o procedimento do neuralnet-lightning
dentro do conjunto de treino daquela fonte:
  - StratifiedKFold de N_FOLDS_INTERNOS partes, com a semente SEED.
  - Em cada fold interno, pos_weight = ruído / sinal do treino desse fold interno.
  - N_INITS inicializações por fold interno. Cada uma para quando o val_sp fica PATIENCE
    épocas sem melhorar, e o melhor checkpoint é o modelo final.
  - Só a inicialização de maior val_sp de cada fold interno é avaliada.

A melhor inicialização de cada fold interno é avaliada em dois conjuntos, e as notas (logits)
são salvas para a avaliação não depender de treinar de novo:
  - validacao: o conjunto de treino inteiro da fonte, como no evaluate do neuralnet-lightning.
    `validacao_ids` marca os eventos que ficaram fora do treino daquele fold interno.
  - teste: o val_idx das GANs daquele fold, não visto pelas GANs nem pelas MLPs.
    `teste_sem_copia` marca os eventos sem cópia idêntica no treino real.

Saída: outputs/TSTR/<NOME_EXPERIMENTO>/<MODELO>/<regiao>/fold_XX/<fonte>/
Rodar novamente o mesmo fold refaz todas as MLPs e sobrescreve os arquivos.
"""

import argparse
import json
import os

import numpy as np
import pytorch_lightning as L
import torch
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint
from sklearn.model_selection import StratifiedKFold

import config as cfg
from training.run_config import MetricsLogger
from TSTR import config as tstr_cfg
from TSTR.dados import montar_fold
from TSTR.models import MODELOS

FONTES = ("real", *tstr_cfg.FONTES_SINTETICAS)
MONITOR = "val_sp"


class CarregadorLotes:
    """
    Lotes de tensores em memória, indexando o lote inteiro de uma vez.

    Substitui DataLoader + TensorDataset, que busca um evento por vez; nas MLPs pequenas isso,
    e não a rede, limita a velocidade do treino. Mesma ideia do TensorBatchLoader do
    neuralnet-lightning.
    """

    def __init__(self, X: torch.Tensor, y: torch.Tensor, indices: np.ndarray = None, shuffle: bool = False):
        self.X = X
        self.y = y
        self.indices = torch.arange(len(X)) if indices is None else torch.as_tensor(indices, dtype=torch.long)
        self.shuffle = shuffle

    def __len__(self) -> int:
        return (len(self.indices) + tstr_cfg.BATCH_SIZE - 1) // tstr_cfg.BATCH_SIZE

    def __iter__(self):
        ordem = self.indices[torch.randperm(len(self.indices))] if self.shuffle else self.indices
        for inicio in range(0, len(ordem), tstr_cfg.BATCH_SIZE):
            lote = ordem[inicio:inicio + tstr_cfg.BATCH_SIZE]
            yield self.X[lote], self.y[lote]


def adicionar_arg_modelo(parser: argparse.ArgumentParser) -> None:
    """--modelo, comum a treino, avaliacao e report; aplicar com tstr_cfg.MODELO = args.modelo."""
    parser.add_argument("--modelo", default=tstr_cfg.MODELO, choices=list(MODELOS),
                        help="Classificador, chave de TSTR.models.MODELOS.")


def adicionar_arg_aumentacao(parser: argparse.ArgumentParser) -> None:
    """--aumentacao, comum a treino e avaliacao; aplicar com tstr_cfg.AUMENTACAO = args.aumentacao."""
    parser.add_argument("--aumentacao", action="store_true", help="Treino real + sintético (FONTES_AUMENTADAS).")


def fontes_do_experimento() -> tuple:
    return tuple(tstr_cfg.FONTES_AUMENTADAS) if tstr_cfg.AUMENTACAO else FONTES


def pasta_do_experimento() -> str:
    """outputs/TSTR/<NOME_EXPERIMENTO>[_aumentacao]/<MODELO>."""
    nome = tstr_cfg.NOME_EXPERIMENTO + ("_aumentacao" if tstr_cfg.AUMENTACAO else "")
    return os.path.join(cfg.OUTPUTS_DIR, "TSTR", nome, tstr_cfg.MODELO)


def config_as_dict() -> dict:
    """Todas as configurações (nomes em MAIÚSCULAS) de TSTR/config.py."""
    return {name: getattr(tstr_cfg, name) for name in dir(tstr_cfg) if name.isupper()}


def calcular_pos_weight(y_treino: np.ndarray) -> float:
    """Eventos de ruído divididos pelos eventos de sinal; 1.0 sem sinal, como no neuralnet-lightning."""
    n_sinal = int((y_treino == 1).sum())
    if n_sinal == 0:
        return 1.0
    return float((y_treino.shape[0] - n_sinal) / n_sinal)


def semente_pesos(fold: int, interno: int, init: int) -> int:
    """Semente distinta e reprodutível por (fold externo, fold interno, inicialização)."""
    return tstr_cfg.SEED * 100_000 + fold * 10_000 + interno * 100 + init


def calcular_notas(modelo: L.LightningModule, X: torch.Tensor, device: str) -> np.ndarray:
    """Logits do modelo para todos os eventos de X, na ordem original."""
    modelo.to(device)
    modelo.eval()
    notas = []
    with torch.no_grad():
        for x, _ in CarregadorLotes(X, torch.zeros(len(X))):
            notas.append(modelo(x.to(device)).squeeze(1).cpu())
    return torch.cat(notas).numpy()


def treinar_init(
    X: torch.Tensor,
    y: torch.Tensor,
    treino_ids: np.ndarray,
    validacao_ids: np.ndarray,
    pos_weight: float,
    pasta_fonte: str,
    nome: str,
    device: str,
) -> dict:
    """Treina uma inicialização de um fold interno. Retorna o registro salvo em <nome>.json."""
    modelo = MODELOS[tstr_cfg.MODELO](
        learning_rate=tstr_cfg.LEARNING_RATE,
        pos_weight=pos_weight,
        input_dim=X.shape[1],
    )

    checkpoint_cb = ModelCheckpoint(
        dirpath=os.path.join(pasta_fonte, "checkpoints"),
        filename=nome,
        monitor=MONITOR,
        mode="max",
        save_top_k=1,
        auto_insert_metric_name=False,
        enable_version_counter=False,  # Sobrescreve em vez de criar <nome>-v1.ckpt
    )
    early_stopping_cb = EarlyStopping(monitor=MONITOR, mode="max", patience=tstr_cfg.PATIENCE)

    trainer = L.Trainer(
        max_epochs=tstr_cfg.MAX_EPOCHS,
        accelerator="gpu" if device == "cuda" else "cpu",
        devices=1,
        logger=MetricsLogger(os.path.join(pasta_fonte, "historico", nome)),
        callbacks=[checkpoint_cb, early_stopping_cb],
        enable_progress_bar=False,
        enable_model_summary=False,
    )
    trainer.fit(
        modelo,
        train_dataloaders=CarregadorLotes(X, y, treino_ids, shuffle=True),
        val_dataloaders=CarregadorLotes(X, y, validacao_ids),
    )

    melhor = checkpoint_cb.best_model_score
    registro = {
        "checkpoint": os.path.relpath(checkpoint_cb.best_model_path, pasta_fonte),
        "pos_weight": pos_weight,
        "best_score": float(melhor) if melhor is not None else None,
        "monitor_metric": MONITOR,
        "epochs": int(trainer.current_epoch),
        "n_treino": int(len(treino_ids)),
        "n_validacao": int(len(validacao_ids)),
    }
    with open(os.path.join(pasta_fonte, "checkpoints", f"{nome}.json"), "w") as f:
        json.dump(registro, f, indent=4)
    return registro


def treinar_fonte(fonte: str, fold: int, conjuntos: dict, pasta_fold: str, device: str) -> None:
    """K-fold interno × inicializações de uma fonte; salva as notas da melhor init de cada fold interno."""
    pasta_fonte = os.path.join(pasta_fold, fonte)
    os.makedirs(pasta_fonte, exist_ok=True)

    # Na aumentação, os sintéticos vêm depois dos n_base reais: fora do k-fold interno e da validação
    aumentada = fonte in tstr_cfg.FONTES_AUMENTADAS
    X_np, y_np = conjuntos["treino"]["real" if aumentada else fonte]
    n_base = len(y_np)
    if aumentada:
        X_sint, y_sint = conjuntos["treino"][tstr_cfg.FONTES_AUMENTADAS[fonte]]
        X_np, y_np = np.concatenate([X_np, X_sint]), np.concatenate([y_np, y_sint])
    X, y = torch.from_numpy(X_np), torch.from_numpy(y_np)
    X_teste, y_teste = conjuntos["teste"]

    kfold = StratifiedKFold(n_splits=tstr_cfg.N_FOLDS_INTERNOS, shuffle=True, random_state=tstr_cfg.SEED)
    for interno, (treino_ids, validacao_ids) in enumerate(kfold.split(np.zeros(n_base), y_np[:n_base])):
        treino_ids = np.concatenate([treino_ids, np.arange(n_base, len(y_np))])
        pos_weight = calcular_pos_weight(y_np[treino_ids])
        print(f"\n  Fold {fold:02d} | {fonte} | interno {interno} | pos_weight = {pos_weight:.4f}")

        registros = {}
        for init in range(tstr_cfg.N_INITS):
            L.seed_everything(semente_pesos(fold, interno, init), workers=True)
            nome = f"interno_{interno}_init_{init}"
            registros[init] = treinar_init(X, y, treino_ids, validacao_ids, pos_weight, pasta_fonte, nome, device)
            print(f"    init {init}: {MONITOR} = {registros[init]['best_score']}")

        # Mesma escolha do evaluate do neuralnet-lightning: maior val_sp
        melhor_init = max(registros, key=lambda i: registros[i]["best_score"] or 0.0)
        melhor_modelo = MODELOS[tstr_cfg.MODELO].load_from_checkpoint(
            os.path.join(pasta_fonte, registros[melhor_init]["checkpoint"]),
            pos_weight=registros[melhor_init]["pos_weight"],
            map_location=device,
        )
        np.savez(
            os.path.join(pasta_fonte, f"notas_interno_{interno}.npz"),
            melhor_init=melhor_init,
            validacao_logits=calcular_notas(melhor_modelo, X[:n_base], device),
            validacao_y=y_np[:n_base],
            validacao_ids=np.sort(validacao_ids),
            teste_logits=calcular_notas(melhor_modelo, torch.from_numpy(X_teste), device),
            teste_y=y_teste,
            teste_sem_copia=conjuntos["teste_sem_copia"],
        )
        print(f"    melhor init: {melhor_init}")


def main(regiao: str, fold: int) -> None:
    if tstr_cfg.MODELO not in MODELOS:
        raise ValueError(f"MODELO inválido: {tstr_cfg.MODELO!r}. Opções: {list(MODELOS)}")

    pasta_experimento = pasta_do_experimento()
    pasta_fold = os.path.join(pasta_experimento, regiao, f"fold_{fold:02d}")

    device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"Região {regiao} | fold {fold:02d}: carregando dados e gerando sintéticos...")
    conjuntos = montar_fold(regiao, fold)

    os.makedirs(pasta_fold, exist_ok=True)
    with open(os.path.join(pasta_experimento, "config.json"), "w") as f:
        json.dump(config_as_dict(), f, indent=4)

    for fonte in fontes_do_experimento():
        treinar_fonte(fonte, fold, conjuntos, pasta_fold, device)

    print(f"\nFold {fold:02d} concluído → {pasta_fold}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--regiao", required=True, help="Chave de REGIOES em TSTR/config.py, ex.: et2_eta2.")
    parser.add_argument("--fold", type=int, required=True, help="Fold externo, das GANs (0 a N_FOLDS - 1).")
    adicionar_arg_modelo(parser)
    adicionar_arg_aumentacao(parser)
    args = parser.parse_args()
    tstr_cfg.MODELO = args.modelo
    tstr_cfg.AUMENTACAO = args.aumentacao

    main(regiao=args.regiao, fold=args.fold)
