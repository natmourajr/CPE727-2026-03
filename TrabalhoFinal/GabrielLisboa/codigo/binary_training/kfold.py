import json
import logging
import os
import warnings
from dataclasses import dataclass
from typing import Callable, Dict, Iterator, List, Tuple

import numpy as np
import pandas as pd
import pytorch_lightning as pl
import torch
import torch.nn as nn
from pytorch_lightning.callbacks import Callback, EarlyStopping, ModelCheckpoint
from sklearn.model_selection import StratifiedKFold

from binary_training.module import BinaryClassifier

logger = logging.getLogger(__name__)

for _noisy in ("pytorch_lightning", "lightning_fabric"):
    logging.getLogger(_noisy).setLevel(logging.WARNING)
for _expected in (r".*smaller than the logging interval", r"Checkpoint directory .* exists and is not empty",
                  r"`isinstance\(treespec, LeafSpec\)` is deprecated"):
    warnings.filterwarnings("ignore", message=_expected)


@dataclass(frozen=True)
class TrainingConfig:
    max_epochs: int = 300
    batch_size: int = 1024
    learning_rate: float = 1e-3
    patience: int = 25
    n_splits: int = 5
    n_inits: int = 5
    seed: int = 512
    accelerator: str = "auto"


class RunPaths:
    """Files of one model in one region."""

    def __init__(self, root: str) -> None:
        self.root = root

    def checkpoint(self, fold: int, init: int) -> str:
        return os.path.join(self.root, "checkpoints", f"fold_{fold}_init_{init}.ckpt")

    def sidecar(self, fold: int, init: int) -> str:
        return os.path.join(self.root, "checkpoints", f"fold_{fold}_init_{init}.json")

    def history(self, fold: int, init: int) -> str:
        return os.path.join(self.root, "history", f"fold_{fold}_init_{init}.csv")

    def val_indices(self, fold: int) -> str:
        return os.path.join(self.root, "folds", f"val_indices_fold_{fold}.npy")

    def scores(self, fold: int) -> str:
        return os.path.join(self.root, "scores", f"fold_{fold}.parquet")

    def cost(self, fold: int) -> str:
        return os.path.join(self.root, "scores", f"fold_{fold}_cost.json")

    @property
    def preprocessor(self) -> str:
        return os.path.join(self.root, "preprocessor.json")

    @property
    def folds_long(self) -> str:
        return os.path.join(self.root, "folds_long.csv")

    @property
    def best_model(self) -> str:
        return os.path.join(self.root, "best_model.json")


class TensorBatchLoader:
    """Batches of in-memory tensors, restricted to `indices`; reshuffled every epoch if `shuffle`."""

    def __init__(self, X: torch.Tensor, y: torch.Tensor, indices: torch.Tensor, batch_size: int,
                 shuffle: bool = False) -> None:
        self.X, self.y = X, y
        self.indices = indices
        self.batch_size = batch_size
        self.shuffle = shuffle

    def __len__(self) -> int:
        return (len(self.indices) + self.batch_size - 1) // self.batch_size

    def __iter__(self) -> Iterator[Tuple[torch.Tensor, torch.Tensor]]:
        order = self.indices[torch.randperm(len(self.indices))] if self.shuffle else self.indices
        for start in range(0, len(order), self.batch_size):
            batch = order[start:start + self.batch_size]
            yield self.X[batch], self.y[batch]


class HistoryCallback(Callback):
    """Per-epoch train loss, validation loss and validation SP."""

    def __init__(self) -> None:
        super().__init__()
        self.rows: List[Dict[str, float]] = []

    def on_train_epoch_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        metrics = trainer.callback_metrics
        row = {"epoch": trainer.current_epoch}
        for name in ("train_loss", "val_loss", "val_sp"):
            row[name] = metrics[name].item() if name in metrics else float("nan")
        self.rows.append(row)
        logger.info("epoch %d | train_loss=%.6f | val_loss=%.6f | val_sp=%.6f",
                    row["epoch"], row["train_loss"], row["val_loss"], row["val_sp"])


def make_splits(y: np.ndarray, n_splits: int, seed: int) -> List[Tuple[np.ndarray, np.ndarray]]:
    return list(StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed).split(np.zeros(len(y)), y))


def pos_weight(y_train: np.ndarray) -> float:
    """Number of background events over number of signal events."""
    n_pos = int((y_train == 1).sum())
    return (len(y_train) - n_pos) / n_pos


def train_one(build_network: Callable[[], nn.Module], X: np.ndarray, y: np.ndarray, fold: int, init: int,
              cfg: TrainingConfig, paths: RunPaths) -> Dict:
    """
    Trains initialisation `init` of fold `fold` (both 1-indexed). Saves the checkpoint of the
    epoch with the highest validation SP, the loss history, the fold's validation indices and a
    JSON sidecar, which is returned.
    """
    splits = make_splits(y, cfg.n_splits, cfg.seed)
    train_ids, val_ids = splits[fold - 1]
    for path in (paths.checkpoint(fold, init), paths.history(fold, init), paths.val_indices(fold)):
        os.makedirs(os.path.dirname(path), exist_ok=True)
    if os.path.exists(paths.checkpoint(fold, init)):
        os.remove(paths.checkpoint(fold, init))
    np.save(paths.val_indices(fold), np.sort(val_ids))

    X_t, y_t = torch.as_tensor(X), torch.as_tensor(y)
    train_loader = TensorBatchLoader(X_t, y_t, torch.as_tensor(train_ids), cfg.batch_size, shuffle=True)
    val_loader = TensorBatchLoader(X_t, y_t, torch.as_tensor(val_ids), cfg.batch_size)

    # Distinct and reproducible initial weights for each (seed, fold, init).
    pl.seed_everything(cfg.seed * 100_000 + fold * 1_000 + init, workers=True, verbose=False)
    weight = pos_weight(y[train_ids])
    model = BinaryClassifier(build_network(), cfg.learning_rate, weight)

    history = HistoryCallback()
    checkpoint = ModelCheckpoint(dirpath=os.path.dirname(paths.checkpoint(fold, init)),
                                 filename=f"fold_{fold}_init_{init}", monitor="val_sp", mode="max",
                                 save_top_k=1, auto_insert_metric_name=False)
    trainer = pl.Trainer(
        max_epochs=cfg.max_epochs,
        callbacks=[EarlyStopping(monitor="val_sp", mode="max", patience=cfg.patience), checkpoint, history],
        accelerator=cfg.accelerator,
        devices=1,
        logger=False,
        enable_progress_bar=False,
        enable_model_summary=False,
    )
    trainer.fit(model, train_dataloaders=train_loader, val_dataloaders=val_loader)

    pd.DataFrame(history.rows).to_csv(paths.history(fold, init), index=False)
    sidecar = {
        "fold": fold,
        "init": init,
        "best_score": float(checkpoint.best_model_score),
        "epochs": int(trainer.current_epoch),
        "n_train": int(len(train_ids)),
        "n_val": int(len(val_ids)),
        "pos_weight": weight,
    }
    with open(paths.sidecar(fold, init), "w") as handle:
        json.dump(sidecar, handle, indent=2)
    logger.info("fold %d, init %d: val_sp=%.6f", fold, init, sidecar["best_score"])
    return sidecar
