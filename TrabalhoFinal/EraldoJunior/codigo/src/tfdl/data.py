"""Leitura dos NTUPLEs do Lorenzetti e montagem do dataset elétron × jato.

Cada entrada da árvore ``physics`` é um cluster (um por seed). O rótulo vem da
origem da amostra: clusters de Z→ee são sinal (1) e de jatos JF17 são fundo (0),
como no estudo do Micael no Lorenzetti (tese, seção 7.3).
"""
from __future__ import annotations

import glob
from dataclasses import dataclass, field

import awkward as ak
import numpy as np
import uproot

SHOWER_SHAPES = ("eratio", "reta", "rhad")
_BRANCHES = ["EventNumber", "avgmu", "cl_et", "cl_eta",
             "cl_eratio", "cl_reta", "cl_rhad"]
# Dois conjuntos de anéis no NTUPLE (reco_trf.py): "std" = topologia padrão, SEM corte sigma
# (DoSigmaCut=False); "l0" = RingsL0, COM corte sigma (célula só entra se E > SigmaCut·σ_ruído, SigmaCut=2).
RINGS_BRANCHES = {"std": "cl_rings_Rings", "l0": "cl_ringsL0"}


@dataclass
class Dataset:
    rings: np.ndarray            # (N, 100) energia por anel, MeV (sem normalizar)
    et: np.ndarray               # (N,) GeV
    eta: np.ndarray
    avgmu: np.ndarray
    label: np.ndarray            # 1 = Z→ee, 0 = jato
    group: np.ndarray            # id único do evento (arquivo, EventNumber) para splits sem vazamento
    ss: dict = field(default_factory=dict)   # shower shapes: eratio, reta, rhad

    def __len__(self):
        return len(self.label)

    def subset(self, idx):
        return Dataset(self.rings[idx], self.et[idx], self.eta[idx], self.avgmu[idx],
                       self.label[idx], self.group[idx], {k: v[idx] for k, v in self.ss.items()})

    @staticmethod
    def concat(parts):
        return Dataset(*(np.concatenate([getattr(p, a) for p in parts])
                         for a in ("rings", "et", "eta", "avgmu", "label", "group")),
                       {k: np.concatenate([p.ss[k] for p in parts]) for k in SHOWER_SHAPES})


def _expand(paths):
    if isinstance(paths, str):
        paths = [paths]
    out = []
    for p in paths:
        out += sorted(glob.glob(p)) or [p]
    return out


def load(paths, label: int, file_offset: int = 0, rings: str = "std") -> Dataset:
    """Lê um ou mais NTUPLEs (aceita glob) e devolve um Dataset com o rótulo dado.

    rings: "std" (sem corte sigma) ou "l0" (com corte sigma), ver RINGS_BRANCHES.
    """
    rb = RINGS_BRANCHES[rings]
    parts = []
    for i, path in enumerate(_expand(paths)):
        a = uproot.open(path)["physics"].arrays(_BRANCHES + [rb], library="ak")
        n = len(a)
        if n == 0:
            continue
        rings_arr = ak.to_numpy(ak.fill_none(ak.pad_none(a[rb], 100, clip=True), 0.0))
        fid = file_offset + i
        parts.append(Dataset(
            rings=rings_arr.astype(np.float32),
            et=ak.to_numpy(a.cl_et).astype(np.float32) / 1000.0,
            eta=ak.to_numpy(a.cl_eta).astype(np.float32),
            avgmu=ak.to_numpy(a.avgmu).astype(np.float32),
            label=np.full(n, label, dtype=np.int64),
            group=(np.int64(fid) << 32) + ak.to_numpy(a.EventNumber).astype(np.int64),
            ss={k: ak.to_numpy(a[f"cl_{k}"]).astype(np.float32) for k in SHOWER_SHAPES},
        ))
    if not parts:
        raise FileNotFoundError(f"nenhum cluster em {paths}")
    return Dataset.concat(parts)


def load_signal_background(sig_paths, bkg_paths, rings: str = "std") -> Dataset:
    s = load(sig_paths, 1, file_offset=0, rings=rings)
    b = load(bkg_paths, 0, file_offset=100000, rings=rings)
    return Dataset.concat([s, b])


def select(ds: Dataset, et_min=15.0, abs_eta_max=2.47) -> Dataset:
    """Corte de aceitação. O Micael usa E_T ≥ 15 GeV e |η| < 2,47 (faixas do NeuralRinger)."""
    ok = (ds.et >= et_min) & (np.abs(ds.eta) < abs_eta_max) & np.isfinite(ds.rings).all(1)
    for v in ds.ss.values():
        ok &= np.isfinite(v)
    return ds.subset(np.flatnonzero(ok))


def normalize_rings(rings: np.ndarray) -> np.ndarray:
    """Normalização r_i / Σ|r_j| (tese, Eq. 6.1). Usa |r| porque, com ruído, anéis podem ser negativos."""
    norm = np.abs(rings).sum(1, keepdims=True)
    norm[norm == 0] = 1.0
    return (rings / norm).astype(np.float32)
