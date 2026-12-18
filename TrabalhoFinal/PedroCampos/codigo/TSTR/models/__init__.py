from .cnn import ModelCNN
from .mlp import ModelMLP

# Nome do classificador (--modelo; padrão em TSTR/config.py: MODELO) -> LightningModule
MODELOS = {
    "MLP": ModelMLP,
    "CNN": ModelCNN,
}

__all__ = ["MODELOS", "ModelCNN", "ModelMLP"]
