"""Incerteza e testes para as análises da revisão.

Duas fontes de variação, medidas separadamente (Bouthillier et al., 2021, "Accounting for variance in machine
learning benchmarks", MLSys; Dietterich, 1998):

- **treino**: muda o subconjunto de treino e a inicialização → desvio entre os modelos de cada fold (e das
  repetições da validação cruzada). Testes: t pareado com a correção de Nadeau e Bengio (2003), na forma para
  validação cruzada repetida de Bouckaert e Frank (2004): variância × (1/J + n_val/n_treino), J = k·r modelos.
- **teste**: o conjunto de teste é finito e é o mesmo para todos os folds → *bootstrap* pareado por evento
  (Efron e Tibshirani, 1993): reamostra eventos inteiros (os dois clusters de um Z→ee juntos) e recalcula a
  métrica média entre os folds.

Todas as métricas aceitam pesos por cluster (peso = nº de vezes que o evento saiu na reamostragem) e tratam
empates de nota como um único limiar (como ``metrics.max_sp`` depois da correção da seção 17).
"""
from __future__ import annotations

import numpy as np
from scipy import stats as sps

from .metrics import OPERATING_POINTS, sp_index


# ------------------------------------------------------------------------------------------- curva ROC ponderada
class Ranked:
    """Notas ordenadas uma vez só (decrescente), com o fim de cada grupo de empate."""

    def __init__(self, score, y):
        score = np.asarray(score, float)
        self.order = np.argsort(-score, kind="stable")
        s = score[self.order]
        self.last = np.r_[s[1:] != s[:-1], True]
        self.ys = np.asarray(y)[self.order].astype(float)
        self.cut_scores = s[self.last]           # nota de cada limiar (score >= nota)


def weighted_roc(rk: Ranked, W):
    """(P_D, P_F) em cada limiar distinto, para cada linha de pesos W (B × n, na ordem original dos clusters)."""
    W = np.atleast_2d(W)
    Ws = W[:, rk.order]
    tp = np.cumsum(Ws * rk.ys, axis=1)[:, rk.last]
    fp = np.cumsum(Ws * (1 - rk.ys), axis=1)[:, rk.last]
    return tp / tp[:, -1:], fp / fp[:, -1:]


def sp_max(pd, pf):
    return sp_index(pd, pf).max(axis=1)


def auc(pd, pf):
    """Área sob a ROC (trapézios; empate conta meio, como na estatística de Mann–Whitney)."""
    z = np.zeros((pd.shape[0], 1))
    pd, pf = np.hstack([z, pd]), np.hstack([z, pf])
    return np.sum((pf[:, 1:] - pf[:, :-1]) * (pd[:, 1:] + pd[:, :-1]) / 2, axis=1)


def pf_at_pd(pd, pf, target):
    """P_F no primeiro limiar (do mais rígido ao mais frouxo) em que P_D ≥ alvo: o diagnóstico "mesmo P_D no teste"
    de scripts/analyze_same_pd.py, sem interpolação."""
    j = np.argmax(pd >= target - 1e-12, axis=1)
    return pf[np.arange(len(pf)), j]


def rates_at(score, y, W, thr):
    """(P_D, P_F) com limiar fixo (score ≥ thr), para cada linha de pesos (produto matriz × vetor)."""
    W = np.atleast_2d(W)
    sel = np.asarray(score) >= thr
    y = np.asarray(y)
    sig, bkg = (y == 1).astype(float), (y == 0).astype(float)
    return (W @ (sel * sig)) / (W @ sig), (W @ (sel * bkg)) / (W @ bkg)


def model_metrics(rk: Ranked, score, y, W, thresholds=None):
    """Métricas de um modelo (um fold) para cada linha de pesos. thresholds: limiares da validação (opcional)."""
    pd, pf = weighted_roc(rk, W)
    out = {"sp_max": sp_max(pd, pf), "auc": auc(pd, pf)}
    for op, target in OPERATING_POINTS.items():
        out[f"pf_same_pd_{op}"] = pf_at_pd(pd, pf, target)
    if thresholds:
        for op, thr in thresholds.items():
            out[f"pd_{op}"], out[f"pf_{op}"] = rates_at(score, y, W, thr)
    return out


# ------------------------------------------------------------------------------------------- bootstrap por evento
def event_index(groups):
    """Índice 0..n_eventos−1 de cada cluster (para reamostrar eventos inteiros)."""
    _, ev = np.unique(groups, return_inverse=True)
    return ev


def bootstrap_weights(ev, B, rng, chunk=250):
    """Gera, em blocos, a matriz de pesos (b × n_clusters): quantas vezes o evento de cada cluster foi sorteado."""
    n_ev = int(ev.max()) + 1
    done = 0
    while done < B:
        b = min(chunk, B - done)
        counts = rng.multinomial(n_ev, np.full(n_ev, 1 / n_ev), size=b)
        yield counts[:, ev].astype(np.float32)          # contagens inteiras pequenas: exatas em float32
        done += b


def bootstrap_draws(scores, y, ev, B=2000, seed=12345, thresholds=None):
    """Métricas por fold (pesos 1) e réplicas do bootstrap da média entre folds, por modelo.

    scores: {modelo: [nota de teste de cada fold]}; thresholds: {modelo: [limiares de validação de cada fold]}.
    Devolve (point, boot): point[m][q] = array (J,) por fold; boot[m][q] = array (B,) da média entre folds.
    A mesma matriz de pesos vale para todos os modelos em cada réplica (bootstrap pareado).
    """
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    thr = thresholds or {}
    ranked = {m: [Ranked(s, y) for s in ss] for m, ss in scores.items()}
    thr_of = {m: (thr.get(m) or [None] * len(ss)) for m, ss in scores.items()}

    def per_fold(m, W):
        return [model_metrics(rk, s, y, W, thr_of[m][k]) for k, (rk, s) in enumerate(zip(ranked[m], scores[m]))]

    ones = np.ones((1, len(y)))
    point = {}
    for m in scores:
        f = per_fold(m, ones)
        point[m] = {q: np.array([x[q][0] for x in f]) for q in f[0]}
    boot = {m: {q: [] for q in point[m]} for m in scores}
    for W in bootstrap_weights(ev, B, rng):
        for m in scores:
            f = per_fold(m, W)
            for q in point[m]:
                boot[m][q].append(np.mean([x[q] for x in f], axis=0))
    return point, {m: {q: np.concatenate(v) for q, v in d.items()} for m, d in boot.items()}


def contrast(point, boot, coefs, metric, level=0.95):
    """Combinação linear Σ c_m · métrica_m (diferença pareada, efeito principal...), pareada por fold.

    Devolve ponto, desvio entre folds de d_j = Σ c_m métrica_{m,j}, folds com d_j > 0, EP e IC do bootstrap, p.
    """
    a = (1 - level) / 2
    d = sum(c * point[m][metric] for m, c in coefs.items())
    bd = sum(c * boot[m][metric] for m, c in coefs.items())
    return {"metric": metric, "delta": float(d.mean()), "d_folds": d,
            "sd_folds": float(d.std(ddof=1)) if len(d) > 1 else np.nan, "folds_pos": int((d > 0).sum()),
            "n_models": len(d), "se_boot": float(bd.std(ddof=1)), "ci_lo": float(np.quantile(bd, a)),
            "ci_hi": float(np.quantile(bd, 1 - a)), "p_boot": p_boot(bd)}


def summarize_models(point, boot, level=0.95):
    """Uma linha por (modelo, métrica): ponto (média entre folds), desvio entre folds, EP e IC do bootstrap."""
    a = (1 - level) / 2
    rows = []
    for m in point:
        for q, folds in point[m].items():
            bq = boot[m][q]
            rows.append({"model": m, "metric": q, "point": float(folds.mean()),
                         "sd_folds": float(folds.std(ddof=1)) if len(folds) > 1 else 0.0, "n_models": len(folds),
                         "se_boot": float(bq.std(ddof=1)), "ci_lo": float(np.quantile(bq, a)),
                         "ci_hi": float(np.quantile(bq, 1 - a))})
    return rows


def bootstrap_models(scores, y, ev, B=2000, seed=12345, thresholds=None, pairs=(), level=0.95):
    """Atalho: intervalos por modelo e por diferença pareada A − B (todas as métricas em comum)."""
    point, boot = bootstrap_draws(scores, y, ev, B, seed, thresholds)
    pair_rows = []
    for A, Bm in pairs:
        for q in (q for q in point[A] if q in point[Bm]):
            r = contrast(point, boot, {A: 1, Bm: -1}, q, level)
            r.pop("d_folds")
            pair_rows.append({"A": A, "B": Bm, **r})
    return summarize_models(point, boot, level), pair_rows


def p_boot(bd):
    """p bilateral de "Δ = 0" pelo bootstrap (mesma conta de scripts/paired_test.py), com piso 1/B."""
    bd = np.asarray(bd)
    return float(max(min(1.0, 2 * min((bd <= 0).mean(), (bd >= 0).mean())), 1 / len(bd)))


# ------------------------------------------------------------------------------------------- testes entre folds
def corrected_ttest(d, rho):
    """t pareado com a variância corrigida de Nadeau e Bengio (2003): (1/J + rho)·s², J modelos, J − 1 g.l.

    Com validação cruzada repetida (J = k·r), é o "corrected repeated k-fold cv test" de Bouckaert e Frank (2004).
    rho = n_val / n_treino (1/(k − 1) no k-fold interno). Devolve (t, p bilateral, EP).
    """
    d = np.asarray(d, float)
    J = len(d)
    se = np.sqrt((1 / J + rho) * d.var(ddof=1))
    if se == 0:
        return 0.0, 1.0, 0.0
    t = d.mean() / se
    return float(t), float(2 * sps.t.sf(abs(t), J - 1)), float(se)


def holm(pvals):
    """Correção de Holm (1979); mesma conta de scripts/paired_test.holm."""
    p = np.asarray(pvals, float)
    m = len(p)
    adj, run = np.empty(m), 0.0
    for i, j in enumerate(np.argsort(p)):
        run = max(run, (m - i) * p[j])
        adj[j] = min(run, 1.0)
    return adj


def binomial_se(p, n):
    """Erro-padrão binomial de uma proporção p estimada com n exemplos: √(p(1 − p)/n)."""
    return float(np.sqrt(p * (1 - p) / n))
