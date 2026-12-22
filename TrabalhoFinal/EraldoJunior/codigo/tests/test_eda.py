"""Testes da análise exploratória e dos classificadores de referência simples (src/tfdl/eda.py)."""
import copy

import numpy as np
import pytest
from scipy import stats as sps

from tfdl import data, eda, grid, metrics, train


def synthetic_condition(n=1500, seed=0, independent=False):
    """Condição sintética com anéis sem normalizar, shower shapes e um teste (1/5 dos eventos ou independente)."""
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n).astype(np.int64)
    prof = np.exp(-np.arange(100) / np.where(y[:, None] == 1, 4.0, 12.0))
    raw = (prof * rng.lognormal(0, 0.3, (n, 100)) * rng.uniform(15e3, 80e3, (n, 1))).astype(np.float32)
    raw[:, 97:] = 0.0                                          # anéis sempre zero (como no corte 2σ)
    reta = np.where(y == 1, rng.normal(0.95, 0.02, n), rng.normal(0.85, 0.06, n)).astype(np.float32)
    rhad = np.where(y == 1, rng.normal(0.01, 0.01, n), rng.normal(0.08, 0.05, n)).astype(np.float32)
    eratio = np.where(y == 1, rng.normal(0.8, 0.1, n), rng.normal(0.5, 0.2, n)).astype(np.float32)
    g = np.arange(n, dtype=np.int64) // 2
    ds = data.Dataset(raw, np.full(n, 30, np.float32), np.zeros(n, np.float32), np.zeros(n, np.float32), y, g,
                      {"reta": reta, "rhad": rhad, "eratio": eratio})
    X = data.normalize_rings(raw)
    if independent:
        dev, test = np.arange(int(0.7 * n)), np.arange(int(0.7 * n), n)
    else:
        dev, test = train.split_test(y, g, seed=0)
    return grid.Condition(X, y, g, dev, test, ds, {})


def poison_test(cond, value=np.nan):
    """Cópia da condição com TODAS as linhas de teste trocadas (anéis normalizados, brutos e shower shapes)."""
    c = copy.deepcopy(cond)
    t = c.test
    c.X[t] = value
    c.ds.rings[t] = value
    for v in c.ds.ss.values():
        v[t] = value
    return c


def folds_of(cond, k=3, repeats=1, seed=0):
    yd, gd = cond.y[cond.dev], cond.groups[cond.dev]
    return [f for r in range(repeats) for f in grid.make_folds(yd, gd, k, seed + r)]


def _flat(obj):
    """Achata dicionários/listas de arrays num único vetor (para comparar resultados inteiros)."""
    if isinstance(obj, dict):
        return np.concatenate([_flat(obj[k]) for k in sorted(obj, key=str)] or [np.zeros(0)])
    if isinstance(obj, (list, tuple)):
        return np.concatenate([_flat(x) for x in obj] or [np.zeros(0)])
    if isinstance(obj, (eda.Logistic, eda.Cut)):
        return _flat({k: v for k, v in vars(obj).items() if k not in ("scaler", "model")})
    if isinstance(obj, (bool, np.bool_)):
        return np.array([float(obj)])
    if isinstance(obj, str):
        return np.array([float(len(obj))])
    return np.asarray(obj, float).ravel()


# ------------------------------------------------------------------ regra de ouro: o teste não entra
@pytest.mark.parametrize("independent", [False, True])
def test_exploration_and_fits_ignore_test_rows(independent):
    cond = synthetic_condition(independent=independent)
    folds = folds_of(cond)
    ks = (1, 2, 4, 100)
    ref = eda.explore(eda.dev_data(cond), folds, ks=ks, Cs=(0.1, 1.0), seed=0, n_scatter=100)
    fits = eda.fit_references(eda.dev_data(cond), folds, Cs=(0.1, 1.0))
    for value in (np.nan, 1e6):
        bad = poison_test(cond, value)
        out = eda.explore(eda.dev_data(bad), folds_of(bad), ks=ks, Cs=(0.1, 1.0), seed=0, n_scatter=100)
        np.testing.assert_array_equal(_flat(out), _flat(ref))
        f2 = eda.fit_references(eda.dev_data(bad), folds_of(bad), Cs=(0.1, 1.0))
        np.testing.assert_array_equal(_flat(f2), _flat(fits))
        for a, b in zip(fits, f2):                              # coeficientes idênticos
            np.testing.assert_array_equal(a["logreg"]["fit"].model.coef_, b["logreg"]["fit"].model.coef_)


def test_dev_data_holds_only_development_rows():
    cond = synthetic_condition()
    dd = eda.dev_data(cond)
    assert len(dd.y) == len(cond.dev)
    np.testing.assert_array_equal(dd.groups, cond.groups[cond.dev])
    assert not np.isin(dd.groups, cond.groups[cond.test]).any()     # separação por evento


def test_folds_are_those_of_run_kfold():
    cond = synthetic_condition()
    yd, gd = cond.y[cond.dev], cond.groups[cond.dev]
    from sklearn.model_selection import StratifiedGroupKFold
    ref = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0).split(np.zeros(len(yd)), yd, gd))
    for (a, b), (c, d) in zip(grid.make_folds(yd, gd, 5, 0), ref):
        np.testing.assert_array_equal(a, c)
        np.testing.assert_array_equal(b, d)


# ------------------------------------------------------------------ camadas e estatísticas
def test_layer_edges_match_calorings_std_topology():
    assert [n for _, n in eda.LAYERS] == [8, 64, 8, 8, 4, 4, 4]
    np.testing.assert_array_equal(eda.layer_edges(), [0, 8, 72, 80, 88, 92, 96, 100])


def test_correlations_match_reference_implementations():
    cond = synthetic_condition()
    dd = eda.dev_data(cond)
    C = eda.corr_matrix(dd.raw)
    ok = dd.raw.std(0) > 0
    np.testing.assert_allclose(C[np.ix_(ok, ok)], np.corrcoef(dd.raw[:, ok], rowvar=False), atol=1e-6)
    assert np.isnan(C[~ok]).all() and np.isnan(C[:, ~ok]).all()     # anel constante: NaN, não 0
    r = eda.label_correlation(dd.X, dd.y)
    for i in (0, 10, 50):
        assert r[i] == pytest.approx(sps.pointbiserialr(dd.y, dd.X[:, i]).statistic, abs=1e-6)
    assert np.isnan(r[~ok]).all()


def test_normalization_induces_negative_correlation():
    """Dados composicionais: com anéis independentes, a divisão pela soma cria correlação negativa entre eles."""
    rng = np.random.default_rng(1)
    raw = rng.lognormal(0, 0.5, (5000, 6))
    assert abs(eda.mean_offdiag(eda.corr_matrix(raw))) < 0.03
    assert eda.mean_offdiag(eda.corr_matrix(data.normalize_rings(raw))) < -0.1


def test_ring_stats_and_zero_fraction():
    X = np.array([[0.0, 1.0], [0.0, 3.0], [2.0, 0.0], [0.0, 1.0]])
    y = np.array([1, 1, 0, 0])
    s = eda.ring_stats(X, y)
    np.testing.assert_allclose(s["eletrons"]["zero_frac"], [1.0, 0.0])
    np.testing.assert_allclose(s["jatos"]["zero_frac"], [0.5, 0.5])
    np.testing.assert_allclose(s["eletrons"]["var"], [0.0, 1.0])


def test_n_for_variance():
    cum = np.array([0.5, 0.9, 0.949, 0.95, 0.99, 1.0])
    assert eda.n_for_variance(cum) == {0.90: 2, 0.95: 4, 0.99: 5}


# ------------------------------------------------------------------ classificadores de referência
def test_sp_max_threshold_reproduces_max_sp():
    rng = np.random.default_rng(2)
    y = rng.integers(0, 2, 800)
    s = np.round(y + rng.normal(0, 0.8, 800), 1)                      # com empates
    thr = eda.sp_max_threshold(s, y)
    pd, pf = metrics.pd_pf(s, y, thr)
    assert metrics.sp_index(pd, pf) == pytest.approx(metrics.max_sp(s, y))


def test_logistic_picks_C_by_validation_sp():
    cond = synthetic_condition()
    dd = eda.dev_data(cond)
    (tr, va), *_ = folds_of(cond)
    lr = eda.fit_logistic(dd.X[tr], dd.y[tr], dd.X[va], dd.y[va], Cs=(1e-3, 1.0, 100.0))
    assert lr.sp_val == max(lr.sp_by_C.values())
    assert lr.C == min(C for C, sp in lr.sp_by_C.items() if sp >= lr.sp_val - 1e-12)   # empate: menor C
    assert lr.sp_val == pytest.approx(metrics.max_sp(lr.score(dd.X[va]), dd.y[va]))


def test_cut_direction_checked_on_validation():
    cond = synthetic_condition()
    dd = eda.dev_data(cond)
    (_, va), *_ = folds_of(cond)
    assert eda.fit_cut("reta", dd.ss["reta"][va], dd.y[va]).sign == 1.0      # elétrons: R_η alto
    c = eda.fit_cut("rhad", dd.ss["rhad"][va], dd.y[va])
    assert c.sign == -1.0 and c.auc_val < 0.5                               # elétrons: R_had baixo
    assert c.sp_val == pytest.approx(metrics.max_sp(-dd.ss["rhad"][va], dd.y[va]))


def test_references_output_format_and_write_final(tmp_path):
    cond = synthetic_condition()
    folds = folds_of(cond, k=3, repeats=2)
    fits = eda.fit_references(eda.dev_data(cond), folds, Cs=(0.1, 1.0))
    res = eda.evaluate_references(fits, cond.X[cond.test], {k: v[cond.test] for k, v in cond.ds.ss.items()},
                                  cond.y[cond.test], k=3)
    assert set(res) == {"logreg", "cut_reta", "cut_rhad", "cut_eratio"}
    for r in res.values():
        assert len(r["folds"]) == 6 and r["folds"][4]["repeat"] == 1
        for f in r["folds"]:
            assert set(f["thresholds"]) == set(metrics.OPERATING_POINTS)
            assert f["val"]["tight"]["pd"] == pytest.approx(0.9, abs=0.01)    # limiar calibrado na validação
    cfg = {"data": {"sig": ["s"], "bkg": ["b"], "rings": "std", "et_min": 15.0, "seed": 0},
           "protocol": {"folds": 3, "final_repeats": 2, "final_inits": 1, "max_epochs": None, "patience": None},
           "config_path": "configs/eda.toml"}
    grid.write_final(tmp_path, cond, res, cfg, {"rule": "referência"})
    z = np.load(tmp_path / "scores.npz")
    assert {f"logreg_fold{j}" for j in range(6)} <= set(z.files)
    np.testing.assert_array_equal(z["test_idx"], cond.test)
    assert (tmp_path / "table.md").read_text().count("logreg") == 2


def test_shift_diagnostic_is_descriptive_and_consistent():
    cond = synthetic_condition(independent=True)
    d = eda.shift_diagnostic(cond)
    assert d["captured_300"][-1] == pytest.approx(1.0, abs=1e-6)            # base completa: 100 % da variância
    assert d["captured_250"][-1] == pytest.approx(1.0, abs=1e-6)
    assert np.all(np.diff(d["captured_300"]) >= -1e-12)
    assert d["n"] == {"250": len(cond.dev), "300": len(cond.test)}
