"""Auditoria dos dados e as referências que faltavam: dummy e gradient boosting.

Uma revisão apontou quatro lacunas: (1) integridade (valores ausentes ou sentinelas, duplicatas, tipos e
cardinalidade); (2) divisão e vazamento; (3) distribuições, escalas, assimetria e redundância; (4) comparação com
modelos mais simples (dummy, lineares, árvores) no mesmo esquema de validação. A divisão por evento, a
padronização e a correlação, a PCA e a regressão logística já existiam; este módulo cobre o resto.

Regras, as mesmas da análise exploratória:

- **Ajustes e escolhas só no desenvolvimento.** ``fit_fold`` recebe arrays do desenvolvimento (treino e validação de
  um fold) e nunca o teste; hiperparâmetros e limiares saem da validação.
- **O teste entra em três lugares, explícitos:** ``evaluate_fold`` (avaliação final, como a das redes) e, como
  **exceções rotuladas**, ``integrity`` e ``near_duplicates``: conferências de qualidade e de vazamento que, por
  definição, precisam olhar o teste (duplicatas entre desenvolvimento e teste, vizinho mais próximo). Elas não usam
  notas de modelo e nenhuma escolha sai delas.

Mesmos dados, seleção, normalização, divisão e folds do trabalho (``grid.load_condition``, ``grid.make_folds``).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import awkward as ak
import numpy as np
import uproot
from scipy import stats as sps
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import NearestNeighbors

from . import data, eda, metrics


# ================================================================================================ A. integridade
def raw_inventory(paths, rings="std") -> dict:
    """Lê os NTUPLEs **antes** de ``data.load`` completar os anéis com zeros e antes da seleção.

    Por cluster: arquivo, EventNumber, posição dentro do evento (ordem no arquivo), nº de anéis gravado, E_T, η e se
    anéis e shower shapes são finitos. Serve para contar o que a seleção remove, para conferir que nenhum cluster
    com menos de 100 anéis (os frontais, com 18, completados com zeros por ``data.load``) sobrevive à seleção, e para
    achar linhas repetidas de (arquivo, EventNumber, posição).
    """
    rb = data.RINGS_BRANCHES[rings]
    cols = {k: [] for k in ("file", "event", "pos", "ring_len", "et", "eta", "rings_finite", "ss_finite")}
    for i, path in enumerate(data._expand(paths)):
        a = uproot.open(path)["physics"].arrays(["EventNumber", "cl_et", "cl_eta", rb] +
                                                [f"cl_{k}" for k in data.SHOWER_SHAPES], library="ak")
        n = len(a)
        if n == 0:
            continue
        ev = ak.to_numpy(a.EventNumber).astype(np.int64)
        start = np.r_[True, ev[1:] != ev[:-1]]                # início de cada sequência contígua de um evento
        run = np.cumsum(start) - 1
        pos = np.arange(n) - np.flatnonzero(start)[run]
        ok = np.ones(n, bool)
        for k in data.SHOWER_SHAPES:
            ok &= np.isfinite(ak.to_numpy(a[f"cl_{k}"]))
        for k, v in (("file", np.full(n, i)), ("event", ev), ("pos", pos), ("ring_len", ak.to_numpy(ak.num(a[rb]))),
                     ("et", ak.to_numpy(a.cl_et).astype(np.float64) / 1000.0),
                     ("eta", ak.to_numpy(a.cl_eta).astype(np.float64)),
                     ("rings_finite", ak.to_numpy(ak.all(np.isfinite(a[rb]), axis=1))), ("ss_finite", ok)):
            cols[k].append(v)
    return {k: np.concatenate(v) for k, v in cols.items()}


def selection_audit(inv: dict, et_min=15.0, abs_eta_max=2.47) -> dict:
    """Quantos clusters cada critério de ``data.select`` remove, se algum cluster incompleto sobra, e linhas
    repetidas de (arquivo, EventNumber, posição no evento): um evento gravado duas vezes no mesmo arquivo."""
    et_ok = inv["et"] >= et_min
    eta_ok = np.abs(inv["eta"]) < abs_eta_max
    fin = inv["rings_finite"] & inv["ss_finite"]
    kept = et_ok & eta_ok & fin
    lens, counts = np.unique(inv["ring_len"], return_counts=True)
    key = np.stack([inv["file"], inv["event"], inv["pos"]], 1)
    _, kc = np.unique(key, axis=0, return_counts=True)
    full = inv["ring_len"] == 100
    return {"n_read": int(len(kept)), "ring_len_counts": {int(a): int(b) for a, b in zip(lens, counts)},
            "removed_et": int((~et_ok).sum()), "removed_eta": int((~eta_ok).sum()),
            "removed_nonfinite": int((~fin).sum()), "n_kept": int(kept.sum()),
            "kept_ring_len_not_100": int((kept & ~full).sum()),
            "max_abs_eta_100_rings": float(np.abs(inv["eta"][full]).max()),
            "min_abs_eta_short_rings": float(np.abs(inv["eta"][~full]).min()) if (~full).any() else None,
            "repeated_file_event_pos": int((kc > 1).sum()),
            "n_events": int(len(np.unique(key[:, :2], axis=0)))}


def _row_keys(A):
    """Uma chave por linha (os bytes da linha), para achar duplicatas exatas."""
    A = np.ascontiguousarray(A)
    return A.view(np.dtype((np.void, A.dtype.itemsize * A.shape[1]))).ravel()


def duplicates(A, y, groups, dev, test) -> dict:
    """Duplicatas exatas de linhas (o vetor de anéis inteiro): dentro do desenvolvimento, dentro do teste, **entre
    desenvolvimento e teste** (vazamento direto), entre eventos diferentes e com rótulos conflitantes (conjuntos)."""
    _, inv, cnt = np.unique(_row_keys(A), return_inverse=True, return_counts=True)
    where = np.full(len(A), -1)
    where[dev], where[test] = 0, 1
    out = {"rows_in_duplicate_sets": int((cnt[inv] > 1).sum()), "duplicate_sets": int((cnt > 1).sum()),
           "within_dev_sets": 0, "within_test_sets": 0, "dev_test_shared_sets": 0, "cross_event_sets": 0,
           "conflicting_label_sets": 0}
    for s in np.flatnonzero(cnt > 1):
        m = np.flatnonzero(inv == s)
        w = where[m]
        out["within_dev_sets"] += int((w == 0).sum() > 1)
        out["within_test_sets"] += int((w == 1).sum() > 1)
        out["dev_test_shared_sets"] += int((w == 0).any() and (w == 1).any())
        out["cross_event_sets"] += int(len(np.unique(groups[m])) > 1)
        out["conflicting_label_sets"] += int(len(np.unique(y[m])) > 1)
    return out


def excess_values(A, top=3) -> list:
    """Valores repetidos em excesso (candidatos a sentinela): os ``top`` valores mais frequentes de todas as
    entradas, com a fração. Num anel contínuo, só o zero deveria se repetir."""
    v, c = np.unique(A.ravel(), return_counts=True)
    o = np.argsort(-c)[:top]
    return [{"value": float(v[i]), "count": int(c[i]), "frac": float(c[i] / A.size)} for i in o]


def zero_origin(raw_std, raw_l0, y, sel_short=0) -> dict:
    """De onde vem cada zero, por camada e por classe, nos mesmos clusters:

    - **geometria**: zero já nos anéis sem corte (``std``): o anel não tem célula (|η| alto, pré-amostrador ausente);
    - **corte 2σ**: diferente de zero sem corte e zero com corte (``l0``): energia abaixo de 2σ do ruído;
    - **preenchimento**: posições completadas até 100 por ``data.load`` (clusters com 18 anéis); depois da seleção
      deveriam ser 0 (``sel_short`` = nº de clusters incompletos que sobreviveram).
    """
    edges = eda.layer_edges()
    out = {"padding_clusters": int(sel_short)}
    for cls, m in (("todos", slice(None)), ("eletrons", y == 1), ("jatos", y == 0)):
        s, l0 = raw_std[m], raw_l0[m]
        geo = s == 0
        cut = (s != 0) & (l0 == 0)
        rows = {}
        for (name, _), a, b in zip(eda.LAYERS, edges[:-1], edges[1:]):
            rows[name] = {"geometria": float(geo[:, a:b].mean()), "corte_2sigma": float(cut[:, a:b].mean()),
                          "zero_l0": float((l0[:, a:b] == 0).mean())}
        rows["todas"] = {"geometria": float(geo.mean()), "corte_2sigma": float(cut.mean()),
                         "zero_l0": float((l0 == 0).mean())}
        out[cls] = rows
    out["l0_zero_but_std_nonzero_negative"] = float(((raw_std < 0) & (raw_l0 == 0)).mean())
    out["l0_nonzero_where_std_zero"] = int(((raw_std == 0) & (raw_l0 != 0)).sum())    # esperado: 0
    out["n_entries"] = int(raw_std.size)
    return out


def integrity(cond) -> dict:
    """EXCEÇÃO ROTULADA (olha o teste, sem notas de modelo e sem escolher nada): qualidade dos dados da condição
    inteira (desenvolvimento + teste), depois da seleção do trabalho."""
    ds = cond.ds
    R = ds.rings
    allf = np.concatenate([R.ravel(), ds.et, ds.eta] + list(ds.ss.values()))
    _, per_event = np.unique(cond.groups, return_counts=True)
    ss = {}
    for k, v in ds.ss.items():
        ss[k] = {"dtype": str(v.dtype), "min": float(v.min()), "max": float(v.max()), "q01": float(np.quantile(v, 0.01)),
                 "q99": float(np.quantile(v, 0.99)), "n_negative": int((v < 0).sum()), "n_above_1": int((v > 1).sum()),
                 "n_unique": int(len(np.unique(v)))}
    sabs = np.abs(R.astype(np.float64)).sum(1) / 1000.0           # Σ|r| em GeV
    nun = np.array([len(np.unique(R[cond.dev, j])) for j in range(R.shape[1])])
    return {"n": int(len(R)), "n_nonfinite": int((~np.isfinite(allf)).sum()),
            "dtypes": {"rings": str(R.dtype), "et": str(ds.et.dtype), "eta": str(ds.eta.dtype),
                       "label": str(cond.y.dtype), "group": str(cond.groups.dtype), "X": str(cond.X.dtype)},
            "all_zero_rings": int((sabs == 0).sum()),
            "sentinel_counts": {str(s): int((allf == s).sum()) for s in (-999.0, -9999.0, 9999.0)},   # igualdade exata
            "excess_values_rings": excess_values(R),
            "frac_negative_rings": float((R < 0).mean()),
            "sum_abs_gev": {"min": float(sabs.min()), **{f"q{int(100 * q):02d}": float(np.quantile(sabs, q))
                                                          for q in (0.01, 0.5, 0.99)}, "max": float(sabs.max())},
            "et_range": [float(ds.et.min()), float(ds.et.max())], "eta_range": [float(ds.eta.min()), float(ds.eta.max())],
            "clusters_per_event": {int(k): int(v) for k, v in enumerate(np.bincount(per_event)) if v},
            "duplicates_rings": duplicates(R, cond.y, cond.groups, cond.dev, cond.test),
            "duplicates_normalized": duplicates(cond.X, cond.y, cond.groups, cond.dev, cond.test),
            "shower_shapes": ss, "n_unique_dev": nun, "constant_rings_dev": np.flatnonzero(nun == 1).tolist(),
            "frac_zero_dev": (R[cond.dev] == 0).mean(0), "frac_negative_dev": (R[cond.dev] < 0).mean(0)}


# ================================================================================================ divisão e vazamento
def split_audit(y, groups, dev, test, folds) -> dict:
    """Conferência da divisão: eventos compartilhados entre desenvolvimento e teste e entre treino e validação de
    cada fold (têm de ser zero) e proporção de classes por fold."""
    gdev, gte = set(groups[dev]), set(groups[test])
    yd, gd = y[dev], groups[dev]
    rows = [{"fold": j, "n_train": int(len(tr)), "n_val": int(len(va)),
             "shared_events": int(len(set(gd[tr]) & set(gd[va]))),
             "sig_frac_train": float(yd[tr].mean()), "sig_frac_val": float(yd[va].mean())}
            for j, (tr, va) in enumerate(folds)]
    return {"dev_test_shared_events": int(len(gdev & gte)), "n_events_dev": len(gdev), "n_events_test": len(gte),
            "sig_frac_dev": float(yd.mean()), "sig_frac_test": float(y[test].mean()), "folds": rows,
            "max_shared_events_in_folds": max(r["shared_events"] for r in rows),
            "sig_frac_val_range": [min(r["sig_frac_val"] for r in rows), max(r["sig_frac_val"] for r in rows)]}


def near_duplicates(X_dev, g_dev, X_test, k=5) -> dict:
    """EXCEÇÃO ROTULADA: distância de cada cluster de teste ao vizinho mais próximo no desenvolvimento, comparada à
    de cada cluster do desenvolvimento ao vizinho mais próximo **de outro evento** no desenvolvimento. Se o teste
    tivesse quase-cópias do desenvolvimento (eventos repetidos com outro ruído), a primeira seria menor. Sem rótulo."""
    nn = NearestNeighbors(n_neighbors=k).fit(X_dev)
    d_te = nn.kneighbors(X_test, 1)[0][:, 0]
    dist, idx = nn.kneighbors(X_dev, k)
    other = g_dev[idx] != g_dev[:, None]
    first = np.where(other.any(1), np.argmax(other, 1), k - 1)
    d_dev = dist[np.arange(len(X_dev)), first]
    thr = float(np.quantile(d_dev, 0.01))
    q = (0.01, 0.05, 0.5)
    return {"test_to_dev": {str(p): float(np.quantile(d_te, p)) for p in q},
            "dev_to_dev_other_event": {str(p): float(np.quantile(d_dev, p)) for p in q},
            "test_frac_below_dev_q01": float((d_te < thr).mean()), "n_test_exact_zero": int((d_te == 0).sum()),
            "d_test": d_te.astype(np.float32), "d_dev": d_dev.astype(np.float32)}


# ================================================================================================ distribuições
def _moments(A):
    sd = A.std(0)
    ok = sd > 0
    sk = np.full(A.shape[1], np.nan)
    ku = np.full(A.shape[1], np.nan)
    sk[ok] = sps.skew(A[:, ok], axis=0)
    ku[ok] = sps.kurtosis(A[:, ok], axis=0)
    return {"mean": A.mean(0), "std": sd, "skew": sk, "kurtosis": ku, "frac_negative": (A < 0).mean(0),
            "frac_zero": (A == 0).mean(0)}


def distributions(raw, X, y) -> dict:
    """Só desenvolvimento. Por anel e por classe (todos, elétrons, jatos): média, desvio, assimetria g₁, curtose
    (excesso), fração de negativos e de zeros, sem e com normalização. Escala: razão entre o maior e o menor desvio.
    Redundância: espectro da covariância (normalizados e z-score), pares com |r| > 0,9 / 0,95 e o maior VIF."""
    out = {}
    for name, A in (("raw", raw.astype(np.float64)), ("norm", X.astype(np.float64))):
        out[name] = {cls: _moments(A if m is None else A[y == m]) for cls, m in eda.CLASSES.items()}
        sd = out[name]["todos"]["std"]
        out[name]["std_ratio_max_min"] = float(sd[sd > 0].max() / sd[sd > 0].min())
    Xn = X.astype(np.float64)
    ok = Xn.std(0) > 0
    Z = (Xn[:, ok] - Xn[:, ok].mean(0)) / Xn[:, ok].std(0)
    C = np.corrcoef(Z, rowvar=False)
    iu = np.triu_indices_from(C, 1)
    vif = np.diag(np.linalg.pinv(C))

    def spectrum(A):
        ev = np.clip(np.linalg.eigvalsh(np.cov(A, rowvar=False))[::-1], 0, None)
        tiny = ev <= 1e-10 * ev[0]
        return {"eigvals": ev, "n_near_zero": int(tiny.sum()), "condition_number": float(ev[0] / ev[~tiny][-1])}

    out["redundancy"] = {"spectrum_norm": spectrum(Xn[:, ok]), "spectrum_z": spectrum(Z),
                         "pairs_abs_r_gt_0.9": int((np.abs(C[iu]) > 0.9).sum()),
                         "pairs_abs_r_gt_0.95": int((np.abs(C[iu]) > 0.95).sum()),
                         "vif_max": float(vif.max()), "vif_median": float(np.median(vif))}
    return out


def kinematics(et, eta, avgmu, y) -> dict:
    """Só desenvolvimento, descritivo. E_T, |η| e µ por classe: quantis, KS e AUC de cada variável sozinha. Os anéis
    normalizados não carregam E_T, mas a forma do chuveiro muda com E_T e η, então a rede pode usá-los indiretamente."""
    out = {}
    for name, v in (("et", et), ("abs_eta", np.abs(eta)), ("avgmu", avgmu)):
        s, b = v[y == 1], v[y == 0]
        out[name] = {"q_sig": np.quantile(s, (0.1, 0.5, 0.9)).tolist(), "q_bkg": np.quantile(b, (0.1, 0.5, 0.9)).tolist(),
                     "ks": float(sps.ks_2samp(s, b).statistic),
                     "auc": float(roc_auc_score(y, v)) if np.ptp(v) > 0 else 0.5}
    return out


# ================================================================================================ B. referências
def sp_dummy_floor(prior) -> dict:
    """Piso analítico. Nota constante: os limiares só aceitam tudo (P_D = P_F = 1) ou nada (0): SP = 0. Notas
    "stratified" (0 ou 1, com P(1) = π): o único ponto interno tem P_D = P_F = π, SP = √(√(π(1−π))·½). Notas
    contínuas aleatórias: a ROC é a diagonal e o máximo esperado é em P_D = P_F = ½: SP = ½."""
    return {"prior": 0.0, "stratified": float(metrics.sp_index(prior, prior)), "uniform": 0.5}


@dataclass
class Dummy:
    """``DummyClassifier`` do scikit-learn: "prior" (nota constante = fração de sinal do treino) ou "stratified"
    (nota 0 ou 1 sorteada com a fração de sinal do treino), sem olhar a entrada."""
    model: DummyClassifier
    strategy: str

    def score(self, X):
        return self.model.predict_proba(X)[:, 1]


@dataclass
class Boosting:
    model: HistGradientBoostingClassifier
    n_iter: int
    params: dict
    sp_val: float
    sp_by_params: dict = field(default_factory=dict)
    seconds: float = 0.0

    def score(self, X):
        if self.n_iter == self.model.n_iter_:
            return self.model.decision_function(X)
        for i, s in enumerate(self.model.staged_decision_function(X), 1):
            if i == self.n_iter:
                return s
        raise ValueError("n_iter maior que o número de iterações do modelo")


def fit_dummy(Xtr, ytr, strategy, seed=0):
    return Dummy(DummyClassifier(strategy=strategy, random_state=seed).fit(Xtr, ytr), strategy)


def fit_boosting(Xtr, ytr, Xva, yva, learning_rates=(0.05, 0.1), leaves=(15, 31, 63), iters=(100, 300, 1000), seed=0):
    """Gradient boosting por histogramas (``HistGradientBoostingClassifier``, ``class_weight="balanced"``, sem o
    ``early_stopping`` interno): grade learning_rate × max_leaf_nodes × max_iter, escolhida pelo SP máximo de
    validação do fold, como no grid search e na regressão logística.

    Para cada (learning_rate, max_leaf_nodes), ajusta uma vez com o maior max_iter e lê as notas nos menores pelas
    iterações intermediárias (``staged_decision_function``): sem early stopping e sem subamostragem, as primeiras m
    iterações de um ajuste longo são exatamente o ajuste com max_iter = m (teste
    ``test_staged_equals_separate_fit``). Ordem de complexidade: max_leaf_nodes, depois learning_rate, depois
    max_iter; em empate, fica a combinação mais simples.
    """
    best, by = None, {}
    t0 = time.perf_counter()
    for lv in sorted(leaves):
        for lr in sorted(learning_rates):
            m = HistGradientBoostingClassifier(learning_rate=lr, max_leaf_nodes=lv, max_iter=max(iters),
                                               early_stopping=False, class_weight="balanced", random_state=seed)
            m.fit(Xtr, ytr)
            want = set(iters)
            for i, s in enumerate(m.staged_decision_function(Xva), 1):
                if i in want:
                    p = {"max_leaf_nodes": lv, "learning_rate": lr, "max_iter": i}
                    sp = metrics.max_sp(s, yva)
                    by[str(p)] = sp
                    if best is None or sp > best[2] + 1e-12:
                        best = (m, i, sp, p)
    return Boosting(best[0], best[1], best[3], best[2], by, time.perf_counter() - t0)


def fit_fold(X, y, tr, va, cfg, seed=0) -> dict:
    """Ajusta as referências de um fold **só com o desenvolvimento** (X e y do desenvolvimento; tr e va, índices
    nele). Devolve, por modelo, o ajuste e os limiares da validação (P_D = 90/95/99 % e SP máximo)."""
    ytr, yva = y[tr], y[va]
    g = cfg["hgb"]
    models = {"dummy_prior": fit_dummy(X[tr], ytr, "prior", seed),
              "dummy_stratified": fit_dummy(X[tr], ytr, "stratified", seed),
              "hgb": fit_boosting(X[tr], ytr, X[va], yva, tuple(g["learning_rate"]), tuple(g["max_leaf_nodes"]),
                                  tuple(g["max_iter"]), seed)}
    fold = {}
    for name, m in models.items():
        s_va = m.score(X[va])
        val_tab, thr = metrics.operating_point_table(s_va, yva)
        fold[name] = {"fit": m, "sp_val_max": metrics.max_sp(s_va, yva), "val": val_tab, "thresholds": thr,
                      "thr_sp": eda.sp_max_threshold(s_va, yva), "prior_train": float(ytr.mean())}
    return fold


def evaluate_fold(fold: dict, X_test, y_test, j, k=None) -> dict:
    """Avaliação no teste (a única entrada do teste nos modelos), no formato de ``grid.run_variants``."""
    out = {}
    for name, f in fold.items():
        m = f["fit"]
        s_te = np.asarray(m.score(X_test), np.float64)
        test_tab, _ = metrics.operating_point_table(s_te, y_test, f["thresholds"])
        pd, pf = metrics.pd_pf(s_te, y_test, f["thr_sp"])
        row = {"fold": j, "init": 0, "sp_val_max": f["sp_val_max"], "sp_test_max": metrics.max_sp(s_te, y_test),
               "auc_test": float(roc_auc_score(y_test, s_te)) if np.ptp(s_te) > 0 else 0.5, "epochs": 0,
               "val": f["val"], "test": test_tab, "thresholds": f["thresholds"], "test_score": s_te,
               "thr_sp_val": f["thr_sp"], "prior_train": f["prior_train"],
               "test_at_val_sp_thr": {"pd": pd, "pf": pf, "sp": float(metrics.sp_index(pd, pf))}}
        if isinstance(m, Boosting):
            row.update(params=m.params, sp_val_by_params=m.sp_by_params, seconds_fit=m.seconds)
        if k:
            row.update(repeat=j // k, fold_in_repeat=j % k)
        out[name] = row
    return out


# ================================================================================================ custo
def tree_cost(model: HistGradientBoostingClassifier, n_iter: int) -> dict:
    """Tamanho do modelo de árvores: nº de árvores, nós, folhas e profundidade média das folhas (comparações por
    candidato ≈ soma das profundidades percorridas)."""
    nodes = leaves = 0
    depth = []
    for preds in model._predictors[:n_iter]:          # uma lista por iteração (uma árvore, binário)
        for p in preds:
            nd = p.nodes
            nodes += len(nd)
            lf = nd["is_leaf"].astype(bool)
            leaves += int(lf.sum())
            depth.append(float(nd["depth"][lf].mean()))
    return {"n_trees": int(n_iter), "nodes": int(nodes), "leaves": int(leaves),
            "mean_leaf_depth": float(np.mean(depth)), "comparisons_per_candidate": float(np.sum(depth))}
