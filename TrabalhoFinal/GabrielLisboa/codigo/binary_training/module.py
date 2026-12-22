from typing import Optional, Tuple

import pytorch_lightning as pl
import torch
import torch.nn as nn

from binary_training.metrics import max_sp_index


class BinaryClassifier(pl.LightningModule):
    """
    Wraps a network that outputs one logit per event. The loss is the binary cross-entropy with
    the positive class weighted by `pos_weight`; `val_sp` is the maximum SP index over the whole
    validation set, used for early stopping and model selection.
    """

    def __init__(self, network: nn.Module, learning_rate: float = 1e-3,
                 pos_weight: Optional[float] = None) -> None:
        super().__init__()
        self.learning_rate = learning_rate
        self.network = network
        if pos_weight is not None:
            pos_weight = torch.as_tensor(pos_weight, dtype=torch.float32).reshape(1)
        self.register_buffer("pos_weight", pos_weight)
        self.criterion = nn.BCEWithLogitsLoss(pos_weight=self.pos_weight)
        self._val_scores: list = []
        self._val_targets: list = []

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)

    def predict_scores(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self(x)).flatten()

    def _step(self, batch: Tuple[torch.Tensor, torch.Tensor]):
        x, y = batch
        y = y.unsqueeze(1).float()
        logits = self(x)
        return self.criterion(logits, y), torch.sigmoid(logits), y.long()

    def training_step(self, batch, batch_idx):
        loss, _, _ = self._step(batch)
        self.log("train_loss", loss, on_step=False, on_epoch=True)
        return loss

    def validation_step(self, batch, batch_idx):
        loss, scores, y = self._step(batch)
        self._val_scores.append(scores.detach())
        self._val_targets.append(y.detach())
        self.log("val_loss", loss)
        return loss

    def on_validation_epoch_end(self) -> None:
        if not self._val_scores:
            return
        self.log("val_sp", max_sp_index(torch.cat(self._val_scores), torch.cat(self._val_targets)))
        self._val_scores.clear()
        self._val_targets.clear()

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=self.learning_rate)
