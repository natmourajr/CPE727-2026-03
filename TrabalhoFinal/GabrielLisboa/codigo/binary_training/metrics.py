from typing import Dict, List

import numpy as np
import torch
from sklearn.metrics import roc_auc_score


def sp_index(pd, fa):
    """SP = sqrt(sqrt(PD (1 - FA)) * (PD + 1 - FA) / 2). Works on floats, arrays and tensors."""
    return ((pd * (1 - fa)) ** 0.5 * (pd + 1 - fa) / 2) ** 0.5


def max_sp_index(scores: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Maximum SP over every decision threshold (0 when a class is absent)."""
    scores = scores.flatten()
    y = targets.flatten().long()
    n_pos = int((y == 1).sum())
    n_neg = y.numel() - n_pos
    if n_pos == 0 or n_neg == 0:
        return torch.zeros((), dtype=torch.float32, device=scores.device)

    order = torch.argsort(scores, descending=True)
    scores, y = scores[order], y[order]
    pd = torch.cumsum(y, 0).float() / n_pos
    fa = torch.cumsum(1 - y, 0).float() / n_neg

    # Only the last of a run of equal scores is a reachable threshold.
    reachable = torch.ones_like(scores, dtype=torch.bool)
    reachable[:-1] = scores[1:] != scores[:-1]
    return sp_index(pd[reachable], fa[reachable]).max()


def operating_points(y_true: np.ndarray, y_score: np.ndarray, targets: Dict[str, float]) -> List[Dict[str, float]]:
    """
    PD, FA and SP at each operating point. The threshold is the (1 - target PD) quantile of the
    signal scores, so every model operates at the same detection probability.
    """
    y_true = np.asarray(y_true).ravel()
    y_score = np.asarray(y_score).ravel()
    signal = y_score[y_true == 1]
    points = []
    for name, target in targets.items():
        threshold = float(np.quantile(signal, 1 - target))
        accept = y_score >= threshold
        pd = float(accept[y_true == 1].mean())
        fa = float(accept[y_true == 0].mean())
        points.append({"operating_point": name, "target_pd": float(target), "threshold": threshold,
                       "pd": pd, "fa": fa, "sp": float(sp_index(pd, fa))})
    return points


def auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    return float(roc_auc_score(y_true, y_score))
