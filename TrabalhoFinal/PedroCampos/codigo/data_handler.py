import polars as pl
import pytorch_lightning as L
import torch
import numpy as np
from torch.utils.data import TensorDataset, DataLoader
from pathlib import Path


def get_rings(
    data_table_glob: Path,
    target: int,
    et_bin_left: float,
    et_bin_right: float,
    eta_bin_left: float,
    eta_bin_right: float,
    et_col: str,
    eta_col: str,
    container_lh_col: str,
    rings_col: str,
    f_cancel_min: float = None
) -> np.ndarray:
    """Anéis brutos (eventos × 100) da região, do target e do corte de likelihood.

    f_cancel_min: corte de qualidade (ver corte_f_cancel); None não corta, como nos treinos
    anteriores ao corte.
    """

    et = pl.col(et_col)
    eta = pl.col(eta_col).abs()
    lh = pl.col(container_lh_col)
    # target=None: só o corte de likelihood, como nos treinos anteriores à coluna TARGET no config.json
    selecao = lh if target is None else (lh if target == 1 else ~lh) & (pl.col("target") == target)
    rings = [pl.col(rings_col).list.get(i).alias(f"rings_{i}") for i in range(100)]

    data_df = (
        pl.scan_parquet(data_table_glob)
        .filter(
            et.is_between(et_bin_left, et_bin_right, closed='left') &
            eta.is_between(eta_bin_left, eta_bin_right, closed='left') &
            selecao
        )
        .select(*rings)
        .collect()
    )

    rings = data_df.to_numpy()
    if f_cancel_min is not None:
        rings, _ = corte_f_cancel(rings, f_cancel_min)
    return rings

def corte_f_cancel(rings: np.ndarray, minimo: float):
    """Remove eventos com soma dos anéis instável. Retorna (anéis mantidos, número removido).

    f_cancel = sum(anéis) / sum(|anéis|): 1 sem cancelamento, perto de 0 quando anéis negativos
    (ruído) cancelam os positivos e a soma, denominador de nomr_energy, fica muito menor que a
    energia real. Mantém f_cancel >= minimo; evento com todos os anéis zero (0/0) é removido.
    Procedimento A do PLANO.md (seção 2): aplicado antes do K-Fold.
    """
    soma_abs = np.abs(rings).sum(axis=1)
    f_cancel = np.divide(rings.sum(axis=1), soma_abs, out=np.zeros(len(rings)), where=soma_abs > 0)
    manter = f_cancel >= minimo
    return rings[manter], int((~manter).sum())

def nomr_energy(data):
    norms = np.abs(data.sum(axis=1))
    norms[norms == 0] = 1
    return data / norms[:, None]

def Norm_Rings(data):
    mean_rings = data.mean(axis=0)
    std_rings = data.std(axis=0)
    std_rings[std_rings == 0] = 1.0 
    norm_rings = (data - mean_rings) / std_rings
    return norm_rings, mean_rings, std_rings

def Denorm_Rings(data, mean_rings, std_rings):
    rings = (data * std_rings) + mean_rings
    return rings
class RingsDataModule(L.LightningDataModule):
    def __init__(
        self,
        batch_size,
        data_path,
        target,
        et_bin_left,
        et_bin_right,
        eta_bin_left,
        eta_bin_right,
        et_col,
        eta_col,
        container_lh_col,
        rings_col
    ):
        super().__init__()
        self.save_hyperparameters()
        self.mean_rings = None
        self.std_rings = None

    def setup(self, stage=None):
        rings = get_rings(
            self.hparams.data_path,
            self.hparams.target,
            self.hparams.et_bin_left,
            self.hparams.et_bin_right,
            self.hparams.eta_bin_left,
            self.hparams.eta_bin_right,
            self.hparams.et_col,
            self.hparams.eta_col,
            self.hparams.container_lh_col,
            self.hparams.rings_col
        )
        # Normalize the rings by energy
        rings_en = nomr_energy(rings)
        # Normalize each ring by mean and std.
        # Testing without normalization for now, as it seems to be causing issues with the model training.
        rings_en_cn, self.mean_rings, self.std_rings = Norm_Rings(rings_en)
        # Convert to PyTorch tensors and create a dataset
        tensor_x = torch.tensor(rings_en_cn, dtype=torch.float32)
        tensor_x = tensor_x.unsqueeze(1)
        self.dataset = TensorDataset(tensor_x)

    def train_dataloader(self):
        return DataLoader(
            self.dataset, 
            batch_size=self.hparams.batch_size, 
            shuffle=True
        )