import torch.nn as nn

from TSTR.models.base import BaseBinaryClassifier


class ModelCNN(BaseBinaryClassifier):
    """
    CNN 1D sobre os 100 anéis: Conv 16 (5) -> MaxPool 2 -> Conv 32 (5) -> Densa 16 -> 1.

    28.321 parâmetros, menos que os ~30,4 mil eventos de treino de cada fold interno no crack.
    A sigmoide da saída fica na perda (BCE com logits) e na avaliação, como na MLP.
    """

    def build_network(self, input_dim: int = 100, filtros_1: int = 16, filtros_2: int = 32,
                      neuronios: int = 16) -> nn.Module:
        """(Batch, input_dim) -> (Batch, 1) logits."""
        return nn.Sequential(
            nn.Unflatten(1, (1, input_dim)),
            nn.Conv1d(1, filtros_1, kernel_size=5, padding="same"),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(filtros_1, filtros_2, kernel_size=5, padding="same"),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(filtros_2 * (input_dim // 2), neuronios),
            nn.ReLU(),
            nn.Linear(neuronios, 1),
        )
