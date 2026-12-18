from typing import Dict, List, TypeVar

import numpy as np
import torch
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score

Number = TypeVar("Number", float, np.ndarray, torch.Tensor)


def sp_index(pd: Number, fa: Number) -> Number:
    """
    SP Index (Ringer): sqrt(sqrt(pd*(1-fa)) * (pd+1-fa)/2).

    pd = probability of detection (recall/sensitivity), fa = false alarm rate (FPR).
    Combines the geometric and arithmetic means of pd and (1-fa) so that the score only
    rewards a threshold if signal efficiency and background rejection improve together.

    Uses the polymorphic `** 0.5` power operator instead of np.sqrt/torch.sqrt, so this
    single implementation works with Python floats, numpy arrays and torch tensors alike -
    it is shared by both the per-epoch training metric (models/base.py, torch tensors) and
    the post-hoc evaluation (numpy arrays).
    """
    return ((pd * (1 - fa)) ** 0.5 * (pd + 1 - fa) / 2) ** 0.5


def max_sp_index(preds: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """
    Highest SP Index reachable over every decision threshold ("maximo do indice SP", the
    NeuralRinger stopping criterion), rather than SP at one arbitrary cut: with the class
    imbalance of this dataset and a pos_weight-weighted loss, the best operating point is
    nowhere near 0.5, so a fixed cut ranks epochs by where their scores happen to sit instead
    of by how separable the two classes are.

    Sweeps the thresholds the ROC visits - one per distinct score, so a cut never splits a
    group of equal scores - and returns the best SP among them (0 when either class is absent).
    """
    scores = preds.flatten()
    y = targets.flatten().long()

    n_pos = int((y == 1).sum())
    n_neg = y.numel() - n_pos
    if n_pos == 0 or n_neg == 0:
        return torch.zeros((), dtype=torch.float32, device=preds.device)

    order = torch.argsort(scores, descending=True)
    scores, y = scores[order], y[order]

    pd_rate = torch.cumsum(y, 0).float() / n_pos
    fa_rate = torch.cumsum(1 - y, 0).float() / n_neg

    # Keep only the last row of each run of equal scores: those are the reachable cuts.
    reachable = torch.ones_like(scores, dtype=torch.bool)
    reachable[:-1] = scores[1:] != scores[:-1]

    return sp_index(pd_rate[reachable], fa_rate[reachable]).max()


# ---------------------------------------------------------------------------
# Métricas da avaliação: cópia de ai/evaluation/summary.py do neuralnet-lightning, para os
# números do TSTR saírem da mesma conta que os do tabelão deles. Mudanças lá devem ser
# trazidas para cá.
# ---------------------------------------------------------------------------

def compute_operating_points(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    targets: Dict[str, float],
) -> List[Dict[str, float]]:
    """
    FA at fixed PD working points, one dict per point (operating_point, target_pd, threshold,
    pd, fa, sp). For each target PD, the threshold is the (1 - PD) quantile of the
    signal-class score distribution, computed on the same events the rates are measured on.
    """
    y_true_arr = np.asarray(y_true).flatten()
    y_prob_arr = np.asarray(y_prob).flatten()
    signal_scores = y_prob_arr[y_true_arr == 1]

    points = []
    for name, target_pd in targets.items():
        threshold = float(np.quantile(signal_scores, 1 - target_pd)) if len(signal_scores) > 0 else 0.5
        y_pred = (y_prob_arr >= threshold).astype(int)

        tn, fp, fn, tp = confusion_matrix(y_true_arr, y_pred, labels=[0, 1]).ravel()
        pd_rate = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        fa_rate = fp / (fp + tn) if (fp + tn) > 0 else 0.0

        points.append({
            "operating_point": name,
            "target_pd": float(target_pd),
            "threshold": threshold,
            "pd": float(pd_rate),
            "fa": float(fa_rate),
            "sp": float(sp_index(pd_rate, fa_rate)),
        })
    return points


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> Dict[str, float]:
    """Threshold-free metrics of one set of predictions (auc_roc, auc_pr, n_signal, n_background)."""
    y_true_arr = np.asarray(y_true).flatten()
    y_prob_arr = np.asarray(y_prob).flatten()

    try:
        auc_roc = float(roc_auc_score(y_true_arr, y_prob_arr))
    except Exception:
        auc_roc = 0.0

    try:
        auc_pr = float(average_precision_score(y_true_arr, y_prob_arr))
    except Exception:
        auc_pr = 0.0

    return {
        "auc_roc": auc_roc,
        "auc_pr": auc_pr,
        "n_signal": int((y_true_arr == 1).sum()),
        "n_background": int((y_true_arr == 0).sum()),
    }
