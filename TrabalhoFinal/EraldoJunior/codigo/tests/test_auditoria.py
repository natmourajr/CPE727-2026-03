"""Testes da auditoria dos dados e das referências dummy e gradient boosting (src/tfdl/auditoria.py),
e do parâmetro de inicialização do protocolo da tese (grid.init_weights)."""
import copy
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from sklearn.ensemble import HistGradientBoostingClassifier

from tfdl import auditoria as au, data, grid, metrics, train

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

CFG = {"hgb": {"learning_rate": [0.1], "max_leaf_nodes": [7], "max_iter": [10, 30]}}


def synthetic_condition(n=1200, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n).astype(np.int64)
    prof = np.exp(-np.arange(100) / np.where(y[:, None] == 1, 4.0, 12.0))
    raw = (prof * rng.lognormal(0, 0.3, (n, 100)) * rng.uniform(15e3, 80e3, (n, 1))).astype(np.float32)
    et = np.where(y == 1, rng.normal(40, 5, n), rng.exponential(20, n) + 15).astype(np.float32)
    eta = rng.uniform(-2.4, 2.4, n).astype(np.float32)
    g = np.arange(n, dtype=np.int64) // 2
    ss = {k: rng.normal(0, 1, n).astype(np.float32) for k in data.SHOWER_SHAPES}
    ds = data.Dataset(raw, et, eta, np.zeros(n, np.float32), y, g, ss)
    dev, test = train.split_test(y, g, seed=0)
    return grid.Condition(data.normalize_rings(raw), y, g, dev, test, ds, {})


def folds_of(cond, k=3):
    return grid.make_folds(cond.y[cond.dev], cond.groups[cond.dev], k, 0)


def summary(fold):
    return [(n, f["sp_val_max"], f["thr_sp"], tuple(sorted(f["thresholds"].items())),
             getattr(f["fit"], "n_iter", None), str(getattr(f["fit"], "params", None))) for n, f in sorted(fold.items())]


# ------------------------------------------------------------------ regra de ouro: o teste não entra
@pytest.mark.parametrize("value", [np.nan, 1e6])
def test_audit_and_fits_ignore_test_rows(value):
    cond = synthetic_condition()
    (tr, va), *_ = folds_of(cond)
    d = cond.dev
    ref = au.fit_fold(cond.X[d], cond.y[d], tr, va, CFG, seed=0)
    ref_dist = au.distributions(cond.ds.rings[d], cond.X[d], cond.y[d])
    ref_kin = au.kinematics(cond.ds.et[d], cond.ds.eta[d], cond.ds.avgmu[d], cond.y[d])
    bad = copy.deepcopy(cond)
    t = bad.test
    bad.X[t] = value
    bad.ds.rings[t] = value
    bad.ds.et[t] = value
    bad.ds.eta[t] = value
    out = au.fit_fold(bad.X[d], bad.y[d], tr, va, CFG, seed=0)
    assert summary(out) == summary(ref)
    np.testing.assert_array_equal(out["hgb"]["fit"].score(cond.X[d][va]), ref["hgb"]["fit"].score(cond.X[d][va]))
    dist = au.distributions(bad.ds.rings[d], bad.X[d], bad.y[d])
    for a in ("raw", "norm"):
        np.testing.assert_array_equal(dist[a]["todos"]["skew"], ref_dist[a]["todos"]["skew"])
    assert au.kinematics(bad.ds.et[d], bad.ds.eta[d], bad.ds.avgmu[d], bad.y[d]) == ref_kin


# ------------------------------------------------------------------ A. integridade
def test_selection_audit_counts_padding_and_repeated_rows():
    inv = {"file": np.zeros(6, int), "event": np.array([0, 0, 1, 2, 0, 3]), "pos": np.array([0, 1, 0, 0, 0, 0]),
           "ring_len": np.array([100, 100, 18, 18, 100, 100]), "et": np.array([20.0, 10.0, 30.0, 30.0, 40.0, 50.0]),
           "eta": np.array([0.1, 0.2, 2.6, 1.0, 2.5, 0.3]),
           "rings_finite": np.array([True, True, True, True, False, True]), "ss_finite": np.ones(6, bool)}
    a = au.selection_audit(inv)
    assert a["removed_et"] == 1 and a["removed_eta"] == 2 and a["removed_nonfinite"] == 1
    assert a["n_kept"] == 3 and a["kept_ring_len_not_100"] == 1     # o cluster 3 (18 anéis, |η| = 1) é sentinela
    assert a["repeated_file_event_pos"] == 1                         # (0, 0, 0) aparece duas vezes
    assert a["ring_len_counts"] == {18: 2, 100: 4}


def test_duplicates_within_and_between_sets():
    A = np.arange(36, dtype=np.float32).reshape(12, 3)
    A[7] = A[1]                       # dev (1) e teste (7): vazamento
    A[4] = A[2]                       # dentro do dev, rótulos diferentes
    A[9] = A[8]                       # dentro do teste
    y = np.array([1, 1, 0, 1, 1, 0, 0, 1, 1, 1, 0, 0])
    out = au.duplicates(A, y, np.arange(12), dev=np.arange(6), test=np.arange(6, 12))
    assert out["duplicate_sets"] == 3 and out["rows_in_duplicate_sets"] == 6
    assert out["dev_test_shared_sets"] == 1 and out["within_dev_sets"] == 1 and out["within_test_sets"] == 1
    assert out["conflicting_label_sets"] == 1 and out["cross_event_sets"] == 3


def test_zero_origin():
    std = np.array([[0.0, 5.0, 1.0] + [1.0] * 97, [0.0, 0.0, -1.0] + [1.0] * 97])
    l0 = np.array([[0.0, 5.0, 0.0] + [1.0] * 97, [0.0, 0.0, 0.0] + [1.0] * 97])
    z = au.zero_origin(std, l0, np.array([1, 0]))
    assert z["eletrons"]["PS"]["geometria"] == pytest.approx(1 / 8)
    assert z["eletrons"]["PS"]["corte_2sigma"] == pytest.approx(1 / 8)
    assert z["jatos"]["PS"]["geometria"] == pytest.approx(2 / 8)
    assert z["l0_nonzero_where_std_zero"] == 0 and z["padding_clusters"] == 0


def test_integrity_on_clean_synthetic():
    i = au.integrity(synthetic_condition())
    assert i["n_nonfinite"] == 0 and i["all_zero_rings"] == 0
    assert i["duplicates_rings"]["duplicate_sets"] == 0
    assert i["dtypes"]["rings"] == "float32" and i["sum_abs_gev"]["min"] > 0


# ------------------------------------------------------------------ divisão
def test_split_audit_zero_overlap_and_detects_injected():
    cond = synthetic_condition()
    folds = folds_of(cond)
    s = au.split_audit(cond.y, cond.groups, cond.dev, cond.test, folds)
    assert s["dev_test_shared_events"] == 0 and s["max_shared_events_in_folds"] == 0
    g = cond.groups.copy()
    g[cond.test[0]] = g[cond.dev[0]]
    assert au.split_audit(cond.y, g, cond.dev, cond.test, folds)["dev_test_shared_events"] == 1


def test_near_duplicates_flags_copies():
    rng = np.random.default_rng(0)
    Xd = rng.normal(size=(400, 5))
    gd = np.arange(400) // 2
    assert au.near_duplicates(Xd, gd, rng.normal(size=(100, 5)))["test_frac_below_dev_q01"] < 0.1
    assert au.near_duplicates(Xd, gd, Xd[:50] + 1e-9)["test_frac_below_dev_q01"] == 1.0


def test_generation_blocks_parse():
    import auditoria_referencias as script
    assert script.blocks(["data/zee/mu300/zee_0008.NTUPLE.root", "data/jets/mu300/jets_0011.NTUPLE.root"]) == \
        {("zee", 8), ("jets", 11)}


# ------------------------------------------------------------------ distribuições
def test_distributions_skew_and_compositional_rank():
    rng = np.random.default_rng(1)
    raw = rng.lognormal(0, 1, (4000, 6))
    X = raw / raw.sum(1, keepdims=True)                       # soma 1: colinearidade exata
    d = au.distributions(raw, X, rng.integers(0, 2, 4000))
    assert np.all(d["raw"]["todos"]["skew"] > 2)               # lognormal(0, 1): assimetria ≈ 6
    assert d["redundancy"]["spectrum_norm"]["n_near_zero"] == 1
    assert set(d["norm"]) >= {"todos", "eletrons", "jatos", "std_ratio_max_min"}


# ------------------------------------------------------------------ B. referências
def test_dummy_floors():
    rng = np.random.default_rng(3)
    y = rng.integers(0, 2, 20000)
    y[:4000] = 1
    X = np.zeros((len(y), 2))
    prior = au.fit_dummy(X, y, "prior")
    assert metrics.max_sp(prior.score(X), y) == 0.0
    strat = au.fit_dummy(X, y, "stratified", seed=1)
    pi = y.mean()
    floor = au.sp_dummy_floor(pi)
    assert metrics.max_sp(strat.score(X), y) == pytest.approx(floor["stratified"], abs=0.01)
    assert floor["prior"] == 0.0 and floor["uniform"] == 0.5


def test_staged_equals_separate_fit():
    """Sem early stopping, as primeiras m iterações de um ajuste longo são o ajuste com max_iter = m."""
    cond = synthetic_condition()
    X, y = cond.X[cond.dev], cond.y[cond.dev]
    kw = dict(learning_rate=0.1, max_leaf_nodes=7, early_stopping=False, class_weight="balanced", random_state=0)
    long = HistGradientBoostingClassifier(max_iter=30, **kw).fit(X, y)
    short = HistGradientBoostingClassifier(max_iter=10, **kw).fit(X, y)
    staged = [s for i, s in enumerate(long.staged_decision_function(X), 1) if i == 10][0]
    np.testing.assert_allclose(staged, short.decision_function(X), rtol=0, atol=1e-12)


def test_boosting_choice_on_validation():
    cond = synthetic_condition()
    X, y = cond.X[cond.dev], cond.y[cond.dev]
    (tr, va), *_ = folds_of(cond)
    b = au.fit_boosting(X[tr], y[tr], X[va], y[va], (0.1, 0.3), (7,), (10, 30))
    assert b.sp_val == max(b.sp_by_params.values())
    assert b.params["max_iter"] == b.n_iter
    assert metrics.max_sp(b.score(X[va]), y[va]) == pytest.approx(b.sp_val)
    first = next(p for p, v in b.sp_by_params.items() if v >= b.sp_val - 1e-12)   # empate: a mais simples
    assert str(b.params) == first
    assert au.tree_cost(b.model, b.n_iter)["n_trees"] == b.n_iter


def test_evaluate_fold_format():
    cond = synthetic_condition()
    d = cond.dev
    tr, va = folds_of(cond)[1]
    fold = au.fit_fold(cond.X[d], cond.y[d], tr, va, CFG, seed=0)
    te = cond.test
    rows = au.evaluate_fold(fold, cond.X[te], cond.y[te], 1, k=3)
    assert set(rows) == {"dummy_prior", "dummy_stratified", "hgb"}
    for r in rows.values():
        assert set(r["thresholds"]) == set(metrics.OPERATING_POINTS) and r["fold"] == 1 and r["repeat"] == 0
        assert len(r["test_score"]) == len(te)
    assert rows["dummy_prior"]["sp_test_max"] == 0.0 and rows["dummy_prior"]["auc_test"] == 0.5
    assert rows["hgb"]["sp_test_max"] > 0.8


# ------------------------------------------------------------------ C. inicialização do protocolo da tese
def _weights(m):
    return [p.detach().clone() for p in m.parameters()]


def test_default_init_is_invariant():
    """Sem 'init' (ou com 'default'), a rede é idêntica à de antes: os resultados antigos não mudam."""
    hp = {"hidden": (128, 64, 32), "dropout": 0.3, "batchnorm": True}
    a = grid.build_model("mlp", hp, 100, seed=7)
    b = grid.build_model("mlp", {**hp, "init": "default"}, 100, seed=7)
    for x, y in zip(_weights(a), _weights(b)):
        assert torch.equal(x, y)


def test_xavier_init():
    hp = {"hidden": (5,), "dropout": 0.0, "batchnorm": False, "init": "xavier_uniform"}
    m = grid.build_model("mlp", hp, 100, seed=0)
    lin = [x for x in m.modules() if isinstance(x, torch.nn.Linear)]
    for layer in lin:
        fan_out, fan_in = layer.weight.shape
        bound = np.sqrt(6 / (fan_in + fan_out))
        assert layer.weight.abs().max().item() <= bound + 1e-7
        if layer.weight.numel() >= 100:                           # com muitos pesos, a faixa toda é usada
            assert layer.weight.abs().max().item() > 0.8 * bound  # (a do Kaiming padrão é menor)
        assert torch.count_nonzero(layer.bias) == 0
    m2 = grid.build_model("mlp", hp, 100, seed=0)
    for x, y in zip(_weights(m), _weights(m2)):
        assert torch.equal(x, y)                                  # reprodutível
    with pytest.raises(ValueError):
        grid.build_model("mlp", {**hp, "init": "outra"}, 100)
