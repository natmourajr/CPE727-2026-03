"""Análise exploratória dos anéis e classificadores de referência simples.

Duas perguntas:

1. O que a estrutura dos anéis (correlação, variância, dimensão efetiva) mostra, e o que ela **não** mostra sobre a
   separação elétron × jato?
2. Quanto do problema um classificador linear (regressão logística) ou um corte numa única variável de chuveiro já
   resolve? São os "classificadores de referência simples" (nome escolhido para não confundir com o Baseline do
   Micael, a MLP de 5 neurônios).

**Regra de ouro: o teste não entra na exploração.** Tudo o que é exploração ou ajuste (correlação, PCA, variância,
escolha de C, sentido e limiar dos cortes) recebe **só** o conjunto de desenvolvimento (treino + validação):
``dev_data`` recorta ``cond.dev`` e as funções abaixo nunca recebem a ``Condition``. O teste aparece em dois lugares
só, ambos explícitos:

- ``evaluate_references``: avaliação final dos classificadores de referência, como a das redes (fase 2 do grid);
- ``shift_diagnostic``: **exceção rotulada**, descritiva, da mudança de distribuição ⟨µ⟩ = 250 → 300 (variância e
  fração de zeros por anel, projeção na PCA ajustada em 250). Nenhuma escolha é feita a partir dela.

Mesmos dados, seleção, normalização, divisão e teste do trabalho (``grid.load_condition``) e os folds de
``train.run_kfold`` (``grid.make_folds``; repetição r usa a semente ``seed + r``, como na revisão, seção 19).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.decomposition import PCA
from sklearn.feature_selection import mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from . import metrics

# Anéis por camada na topologia padrão do CaloRings do Lorenzetti (esilvaju/lorenzetti, commit e3b889f,
# reconstruction/calorimeter/CaloRingsBuilder/python/CaloRingsBuilder.py: N_RINGS = [8, 64, 8, 8, 4, 4, 4] na ordem de
# LAYERS_RINGS = PS, EM1, EM2, EM3, HAD1, HAD2, HAD3). Os NTUPLEs têm 100 anéis por cluster central (|η| < 2,5);
# os de 18 são os clusters frontais, que a seleção |η| < 2,47 remove.
LAYERS = (("PS", 8), ("EM1", 64), ("EM2", 8), ("EM3", 8), ("HAD1", 4), ("HAD2", 4), ("HAD3", 4))
CS = (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0)
KS = (1, 2, 4, 8, 16, 32, 100)
VARIANCE_TARGETS = (0.90, 0.95, 0.99)
CUT_VARIABLES = ("reta", "rhad", "eratio")
CLASSES = {"todos": None, "eletrons": 1, "jatos": 0}


def layer_edges():
    """Índice do primeiro anel de cada camada e o fim: [0, 8, 72, 80, 88, 92, 96, 100]."""
    return np.cumsum([0] + [n for _, n in LAYERS])


# ------------------------------------------------------------------------------------------------ dados
@dataclass
class DevData:
    """Só o conjunto de desenvolvimento (treino + validação) de uma condição."""
    X: np.ndarray            # anéis normalizados (entrada das redes)
    raw: np.ndarray          # anéis sem normalizar (MeV), antes de dividir pela soma
    y: np.ndarray
    groups: np.ndarray
    ss: dict                 # shower shapes: reta, rhad, eratio


def dev_data(cond) -> DevData:
    d = cond.dev
    return DevData(cond.X[d], cond.ds.rings[d], cond.y[d], cond.groups[d], {k: v[d] for k, v in cond.ds.ss.items()})


def _by_class(X, y, cls):
    return X if cls is None else X[y == cls]


# ------------------------------------------------------------------------------------------------ correlação
def corr_matrix(X):
    """Pearson entre colunas; anel constante (ex.: sempre zero com o corte 2σ) dá NaN, em vez de um 0 enganoso."""
    X = np.asarray(X, float)
    Xc = X - X.mean(0)
    cov = Xc.T @ Xc / len(X)
    sd = np.sqrt(np.diag(cov))
    with np.errstate(invalid="ignore", divide="ignore"):
        C = cov / np.outer(sd, sd)
    C[(sd == 0)[:, None] | (sd == 0)[None, :]] = np.nan
    return np.clip(C, -1, 1)


def label_correlation(X, y):
    """Correlação ponto-bisserial de cada anel com o rótulo (= Pearson com y ∈ {0, 1}); NaN para anel constante."""
    X, y = np.asarray(X, float), np.asarray(y, float)
    Xc, yc = X - X.mean(0), y - y.mean()
    sd = X.std(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        r = (Xc * yc[:, None]).mean(0) / (sd * yc.std())
    r[sd == 0] = np.nan
    return r


def mutual_information(X, y, n_neighbors=3, seed=0):
    """Informação mútua anel × rótulo (nats), estimador de k vizinhos (Kraskov et al., 2004; Ross, 2014), que capta
    dependência não linear. Anel constante → 0."""
    return mutual_info_classif(np.asarray(X, float), y, discrete_features=False, n_neighbors=n_neighbors,
                               random_state=seed)


def mean_offdiag(C):
    m = ~np.eye(len(C), dtype=bool) & np.isfinite(C)
    return float(C[m].mean())


def ring_stats(X, y):
    """Média, variância e fração de valores exatamente zero de cada anel, por classe e com as classes juntas."""
    out = {}
    for cname, cls in CLASSES.items():
        Z = _by_class(X, y, cls)
        out[cname] = {"mean": Z.mean(0), "var": Z.var(0), "zero_frac": (Z == 0).mean(0)}
    return out


def describe(dd: DevData, n_neighbors=3, seed=0):
    """Correlações (normalizados e sem normalizar, por classe), correlação e informação mútua com o rótulo,
    variância e zeros. Só desenvolvimento; sem ajuste (nada a escolher), então sem folds."""
    out = {"corr": {}, "corr_mean_offdiag": {}}
    for rep, X in (("normalizados", dd.X), ("sem_normalizar", dd.raw)):
        for cname, cls in CLASSES.items():
            C = corr_matrix(_by_class(X, dd.y, cls))
            out["corr"][(rep, cname)] = C
            out["corr_mean_offdiag"][(rep, cname)] = mean_offdiag(C)
    out["label_corr"] = label_correlation(dd.X, dd.y)
    out["label_corr_raw"] = label_correlation(dd.raw, dd.y)
    out["mi"] = mutual_information(dd.X, dd.y, n_neighbors, seed)
    out["stats"] = ring_stats(dd.X, dd.y)
    out["stats_raw"] = ring_stats(dd.raw, dd.y)
    s = dd.X.sum(1)                                  # soma dos normalizados (< 1 quando há anéis negativos)
    out["sum_normalized"] = {"mean": float(s.mean()), "min": float(s.min()), "max": float(s.max())}
    out["n"] = {c: int(len(_by_class(dd.X, dd.y, cls))) for c, cls in CLASSES.items()}
    return out


# ------------------------------------------------------------------------------------------------ PCA
def fit_pca(Xtr, standardize):
    """PCA ajustada no treino do fold; com standardize, depois de um z-score também ajustado no treino."""
    sc = StandardScaler().fit(Xtr) if standardize else None
    p = PCA(svd_solver="full").fit(sc.transform(Xtr) if sc else Xtr)
    return sc, p


def pca_transform(sc, p, X, k=None):
    Z = p.transform(sc.transform(X) if sc else X)
    return Z if k is None else Z[:, :k]


def n_for_variance(cum, targets=VARIANCE_TARGETS):
    """Nº de componentes para atingir cada fração da variância (primeiro k com acumulada ≥ alvo)."""
    return {t: int(np.argmax(cum >= t - 1e-12) + 1) for t in targets}


# ------------------------------------------------------------------------------------------------ classificadores
def sp_max_threshold(score, y):
    """Limiar (score ≥ limiar) em que o SP é máximo, com o mesmo tratamento de empates de ``metrics.max_sp``."""
    score, y = np.asarray(score, float), np.asarray(y)
    order = np.argsort(-score, kind="stable")
    s, ys = score[order], y[order]
    last = np.r_[s[1:] != s[:-1], True]
    pd = np.cumsum(ys)[last] / max(ys.sum(), 1)
    pf = np.cumsum(1 - ys)[last] / max((1 - ys).sum(), 1)
    return float(s[last][np.argmax(metrics.sp_index(pd, pf))])


@dataclass
class Logistic:
    scaler: StandardScaler
    model: LogisticRegression
    C: float
    sp_val: float
    sp_by_C: dict

    def score(self, X):
        return self.model.decision_function(self.scaler.transform(X))


def fit_logistic(Xtr, ytr, Xva, yva, Cs=CS, max_iter=5000, class_weight="balanced"):
    """Regressão logística com penalidade L2 e entradas padronizadas no treino; C escolhido pelo SP máximo da
    validação, como no grid search (em empate, o menor C: o modelo mais regularizado). O peso de classe "balanced"
    é o análogo do pos_weight das redes. A nota é o logit (decision_function), monótona na probabilidade."""
    sc = StandardScaler().fit(Xtr)
    A, Av = sc.transform(Xtr), sc.transform(Xva)
    best, sp_by_C = None, {}
    for C in Cs:
        m = LogisticRegression(C=C, class_weight=class_weight, max_iter=max_iter).fit(A, ytr)
        sp = metrics.max_sp(m.decision_function(Av), yva)
        sp_by_C[float(C)] = sp
        if best is None or sp > best[1] + 1e-12:
            best = (m, sp, float(C))
    return Logistic(sc, best[0], best[2], best[1], sp_by_C)


@dataclass
class Cut:
    variable: str
    sign: float              # +1: aceita valores altos; −1: aceita valores baixos
    auc_val: float
    sp_val: float

    def score(self, v):
        return self.sign * np.asarray(v, float)


def fit_cut(variable, v_va, y_va):
    """Corte numa variável: o sentido é o que dá AUC ≥ 0,5 na validação (conferido, não suposto)."""
    auc = float(roc_auc_score(y_va, v_va))
    c = Cut(variable, 1.0 if auc >= 0.5 else -1.0, auc, 0.0)
    c.sp_val = metrics.max_sp(c.score(v_va), y_va)
    return c


def pca_lr_curve(dd: DevData, folds, ks=KS, Cs=CS, max_iter=5000):
    """SP máximo de validação da regressão logística sobre as k primeiras componentes (PCA ajustada no treino do
    fold), com os anéis normalizados e padronizados. A pergunta: as componentes de maior variância separam?"""
    rows = []
    for j, (tr, va) in enumerate(folds):
        for standardize in (False, True):
            sc, p = fit_pca(dd.X[tr], standardize)
            cum = np.cumsum(p.explained_variance_ratio_)
            Ztr_all, Zva_all = pca_transform(sc, p, dd.X[tr]), pca_transform(sc, p, dd.X[va])
            for k in ks:
                k_eff = min(k, Ztr_all.shape[1])
                lr = fit_logistic(Ztr_all[:, :k_eff], dd.y[tr], Zva_all[:, :k_eff], dd.y[va], Cs, max_iter)
                rows.append({"fold": j, "standardize": standardize, "k": k, "sp_val": lr.sp_val, "C": lr.C,
                             "var_explained": float(cum[k_eff - 1])})
    return rows


def pca_summary(dd: DevData, folds):
    """Variância explicada acumulada (por fold) e nº de componentes para 90/95/99 %, normalizados e z-score."""
    out = {}
    for standardize in (False, True):
        cums = np.array([np.cumsum(fit_pca(dd.X[tr], standardize)[1].explained_variance_ratio_) for tr, _ in folds])
        out[standardize] = {"cum": cums, "n_for": [n_for_variance(c) for c in cums]}
    return out


def pca_scatter(dd: DevData, folds, n_per_class=2000, seed=0):
    """PC1 × PC2 da validação do primeiro fold, com a PCA ajustada no treino dele (pontos fora do ajuste)."""
    tr, va = folds[0]
    rng = np.random.default_rng(seed)
    out = {}
    for standardize in (False, True):
        sc, p = fit_pca(dd.X[tr], standardize)
        Z, y = pca_transform(sc, p, dd.X[va], 2), dd.y[va]
        pick = np.concatenate([rng.permutation(np.flatnonzero(y == c))[:n_per_class] for c in (1, 0)])
        out[standardize] = {"Z": Z[pick], "y": y[pick], "evr": p.explained_variance_ratio_[:2]}
    return out


def explore(dd: DevData, folds, ks=KS, Cs=CS, n_neighbors=3, seed=0, n_scatter=2000, max_iter=5000):
    """Toda a exploração de uma condição. Recebe só o desenvolvimento (``DevData``) e os folds dele."""
    return {"describe": describe(dd, n_neighbors, seed), "pca": pca_summary(dd, folds),
            "pca_lr": pca_lr_curve(dd, folds, ks, Cs, max_iter), "scatter": pca_scatter(dd, folds, n_scatter, seed)}


def fit_references(dd: DevData, folds, Cs=CS, max_iter=5000, cut_variables=CUT_VARIABLES):
    """Ajusta os classificadores de referência em cada fold, só com o desenvolvimento: regressão logística (C pela
    validação) e cortes em uma variável (sentido pela validação). Limiares da validação: P_D = 90/95/99 % e SP máx."""
    fits = []
    for j, (tr, va) in enumerate(folds):
        yva = dd.y[va]
        lr = fit_logistic(dd.X[tr], dd.y[tr], dd.X[va], yva, Cs, max_iter)
        models = {"logreg": (lr, lr.score(dd.X[va]))}
        for v in cut_variables:
            c = fit_cut(v, dd.ss[v][va], yva)
            models[f"cut_{v}"] = (c, c.score(dd.ss[v][va]))
        fold = {}
        for name, (m, s_va) in models.items():
            val_tab, thr = metrics.operating_point_table(s_va, yva)
            fold[name] = {"fit": m, "sp_val_max": metrics.max_sp(s_va, yva), "val": val_tab, "thresholds": thr,
                          "thr_sp": sp_max_threshold(s_va, yva)}
        fits.append(fold)
    return fits


def evaluate_references(fits, X_test, ss_test, y_test, k=None):
    """Avaliação no teste (a única entrada do teste aqui), no formato de ``grid.run_variants``.

    Além do SP máximo de teste (limiar no próprio teste, como nas redes), registra o SP no limiar de SP máximo
    escolhido na validação, que é o número de um corte usável."""
    results = {}
    for name in fits[0]:
        rows = []
        for j, fold in enumerate(fits):
            f = fold[name]
            m = f["fit"]
            s_te = m.score(X_test) if isinstance(m, Logistic) else m.score(ss_test[m.variable])
            test_tab, _ = metrics.operating_point_table(s_te, y_test, f["thresholds"])
            pd, pf = metrics.pd_pf(s_te, y_test, f["thr_sp"])
            row = {"fold": j, "init": 0, "sp_val_max": f["sp_val_max"], "sp_test_max": metrics.max_sp(s_te, y_test),
                   "epochs": 0, "val": f["val"], "test": test_tab, "thresholds": f["thresholds"],
                   "test_score": s_te, "thr_sp_val": f["thr_sp"], "test_at_val_sp_thr": {
                       "pd": pd, "pf": pf, "sp": float(metrics.sp_index(pd, pf))}}
            if isinstance(m, Logistic):
                row.update(C=m.C, sp_val_by_C=m.sp_by_C)
            else:
                row.update(sign=m.sign, auc_val=m.auc_val)
            if k:
                row.update(repeat=j // k, fold_in_repeat=j % k)
            rows.append(row)
        results[name] = {"name": name, "model": name, "combo": "", "folds": rows}
    return results


# ------------------------------------------------------------------------------------------------ deslocamento
def shift_diagnostic(cond, n_pc=10):
    """EXCEÇÃO ROTULADA à regra do teste: descreve a mudança ⟨µ⟩ = 250 (desenvolvimento) → 300 (teste independente).

    Descritivo apenas; nada do que sai daqui é usado em escolha nenhuma. Mede: variância e fração de zeros por anel
    nos dois conjuntos; projeção nas componentes da PCA ajustada **em 250** (média e desvio de PC1 e PC2 por classe);
    fração da variância de 300 captada pelas k primeiras componentes de 250.
    """
    Xd, yd = cond.X[cond.dev].astype(np.float64), cond.y[cond.dev]
    Xt, yt = cond.X[cond.test].astype(np.float64), cond.y[cond.test]
    sc, p = fit_pca(Xd, False)
    proj = {}
    for nm, X, y in (("250", Xd, yd), ("300", Xt, yt)):
        Z = pca_transform(sc, p, X, n_pc)
        proj[nm] = {c: {"mean": _by_class(Z, y, cls).mean(0), "sd": _by_class(Z, y, cls).std(0)}
                    for c, cls in CLASSES.items()}
    Zt = pca_transform(sc, p, Xt)
    tot = Xt.var(0).sum()
    captured = np.cumsum(Zt.var(0)) / tot          # base ortonormal de 250: soma das variâncias projetadas
    return {"stats_250": ring_stats(Xd, yd), "stats_300": ring_stats(Xt, yt), "proj": proj,
            "captured_300": captured, "captured_250": np.cumsum(p.explained_variance_ratio_),
            "n": {"250": len(yd), "300": len(yt)}}
