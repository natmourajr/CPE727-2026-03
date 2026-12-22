"""Figuras de mérito do trigger: P_D, P_F, índice SP e limiares por ponto de operação."""
from __future__ import annotations

import numpy as np

# Pontos de operação do Micael (tese p. 88–89): P_D alvo em cada um.
OPERATING_POINTS = {"tight": 0.90, "medium": 0.95, "loose": 0.99}


def sp_index(pd, pf):
    """Índice SP (tese, Eq. 3.4): sqrt( sqrt(P_D (1-P_F)) · (P_D + 1 - P_F)/2 )."""
    pd, pf = np.asarray(pd, float), np.asarray(pf, float)
    return np.sqrt(np.sqrt(pd * (1 - pf)) * (pd + (1 - pf)) / 2)


def threshold_for_pd(score_sig, target_pd):
    """Limiar que aprova a fração target_pd do sinal (score >= limiar)."""
    return float(np.quantile(score_sig, 1 - target_pd))


def pd_pf(score, y, thr):
    sel = score >= thr
    return float(sel[y == 1].mean()), float(sel[y == 0].mean())


def max_sp(score, y):
    """SP máximo sobre todos os limiares (critério de parada do treino).

    Só avalia limiares onde o score muda: eventos com o mesmo score entram ou saem juntos. Sem isso,
    uma rede com saída constante recebia um SP que dependia só da ordem dos eventos (até 100 % com a
    validação ordenada por rótulo). Score com NaN devolve 0 (rede divergiu).
    """
    score, y = np.asarray(score, float), np.asarray(y)
    if np.isnan(score).any():
        return 0.0
    order = np.argsort(-score, kind="stable")
    s, ys = score[order], y[order]
    last = np.r_[s[1:] != s[:-1], True]          # último evento de cada grupo de empate
    pd = np.cumsum(ys)[last] / max(ys.sum(), 1)
    pf = np.cumsum(1 - ys)[last] / max((1 - ys).sum(), 1)
    return float(sp_index(pd, pf).max())


def operating_point_table(score, y, thresholds=None):
    """P_D, P_F e SP em cada ponto de operação. Se thresholds=None, calibra no próprio conjunto."""
    if thresholds is None:
        thresholds = {op: threshold_for_pd(score[y == 1], t) for op, t in OPERATING_POINTS.items()}
    out = {}
    for op, thr in thresholds.items():
        pd, pf = pd_pf(score, y, thr)
        out[op] = {"thr": thr, "pd": pd, "pf": pf, "sp": float(sp_index(pd, pf))}
    return out, thresholds
