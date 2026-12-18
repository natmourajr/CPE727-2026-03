"""Testes das extensões da revisão: variantes, CV repetida, poucos rótulos, curvas,
z-score, grade da rodada 2 e estatística (src/tfdl/stats.py)."""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from sklearn.metrics import roc_auc_score

from tfdl import grid, metrics, stats, train
from test_grid import CONDITIONS, ROOT, one_thread, synthetic, synthetic_condition  # noqa: F401

PROT = {"folds": 3, "max_epochs": 4, "patience": 2}


def _script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(ROOT / "scripts"))
    spec.loader.exec_module(mod)
    return mod


# ------------------------------------------------------------------ rodada 2 do grid
@pytest.mark.parametrize("cond", CONDITIONS)
def test_round2_grid_contains_round1(cond):
    """A rodada 2 tem a rodada 1 inteira (mesmos hiperparâmetros efetivos) e os tamanhos declarados."""
    r1 = grid.load_config(ROOT / f"configs/grid/{cond}.toml")
    r2 = grid.load_config(ROOT / f"configs/grid_r2/{cond}.toml")
    assert r2["data"] == r1["data"] and r2["reference"] == r1["reference"]
    sizes = {n: len(grid.combos(m)) for n, m in r2["models"].items()}
    assert sizes == {"baseline": 16, "baseline_bn": 16, "deep": 32, "deep_reg": 240, "ae": 45}
    assert r2["protocol"]["final_repeats"] == 3 and r2["protocol"]["tie_se"] == r1["protocol"]["tie_se"]
    for name, m1 in r1["models"].items():
        hp2 = [grid.hyperparams(r2, name, c) for c in grid.combos(r2["models"][name])]
        for c in grid.combos(m1):
            assert grid.hyperparams(r1, name, c) in hp2, (name, c)
        assert grid.hyperparams(r1, name, m1["fixed"]) == grid.hyperparams(r2, name, r2["models"][name]["fixed"])


# ------------------------------------------------------------------ z-score
def test_standardize_uses_train_fold_only_and_adds_no_parameters():
    X, y, _ = synthetic(600)
    hp = {"hidden": (5,), "dropout": 0.0, "batchnorm": False, "standardize": True}
    m = grid.build_model("mlp", hp, 100, X[:400], seed=1)
    z = m.net[0]
    assert isinstance(z, grid.Standardize)
    assert np.allclose(z.mean.numpy(), X[:400].mean(0)) and not np.allclose(z.mean.numpy(), X.mean(0))
    out = z(torch.as_tensor(X[:400])).numpy()
    ok = X[:400].std(0) > 1e-12
    assert np.allclose(out.mean(0), 0, atol=1e-4) and np.allclose(out.std(0)[ok], 1, atol=1e-3)
    assert grid.n_params_of("mlp", hp) == grid.n_params_of("mlp", {**hp, "standardize": False}) == (511, 511)
    # pesos sorteados iguais aos da rede sem z-score (a camada não consome o gerador)
    plain = grid.build_model("mlp", {**hp, "standardize": False}, 100, X[:400], seed=1)
    assert all(torch.equal(a, b) for a, b in zip(m.net[1].state_dict().values(), plain.net.state_dict().values()))


# ------------------------------------------------------------------ callback por época não muda o treino
def test_on_epoch_callback_does_not_change_training(one_thread):
    X, y, _ = synthetic(800)
    hp = {"hidden": (16,), "dropout": 0.3, "batchnorm": True, "lr": 1e-3, "weight_decay": 1e-4, "batch": 128}
    res = []
    for curves in (False, True):
        model, rec = grid.train_one("mlp", hp, X[:600], y[:600], X[600:], y[600:], seed=3,
                                    protocol={"max_epochs": 6, "patience": 6}, ae_cfg={}, curves=curves)
        res.append((model, rec))
    (m0, r0), (m1, r1) = res
    assert r0["sp_val"] == r1["sp_val"] and r0["epochs"] == r1["epochs"]
    assert all(torch.equal(a, b) for a, b in zip(m0.state_dict().values(), m1.state_dict().values()))
    c = r1["curve"]
    assert set(c) == {"train_loss", "train_sp", "val_loss", "val_sp"} and all(len(v) == 6 for v in c.values())
    assert max(c["val_sp"]) == pytest.approx(r1["sp_val"], abs=1e-5)


# ------------------------------------------------------------------ poucos rótulos
def test_label_subsample_is_stratified_and_deterministic():
    y = np.r_[np.ones(700, int), np.zeros(300, int)]
    a = grid.label_subsample(y, 0.1, seed=5)
    assert np.bincount(y[a]).tolist() == [30, 70]
    assert np.array_equal(a, grid.label_subsample(y, 0.1, seed=5))
    assert not np.array_equal(a, grid.label_subsample(y, 0.1, seed=6))
    assert np.bincount(y[grid.label_subsample(y, 0.001, seed=0)]).tolist() == [1, 1]


def test_few_labels_classifier_sees_subset_ae_sees_all(monkeypatch, one_thread):
    X, y, _ = synthetic(1000)
    seen = {}
    real_ae, real_fit = train.fit_autoencoder, train.fit_classifier

    def spy_ae(Xtr, Xval, **kw):
        seen["ae"] = len(Xtr)
        return real_ae(Xtr, Xval, **kw)

    def spy_fit(model, Xtr, ytr, Xval, yval, **kw):
        seen["clf"], seen["batch"] = len(Xtr), kw["batch"]
        return real_fit(model, Xtr, ytr, Xval, yval, **kw)

    monkeypatch.setattr(train, "fit_autoencoder", spy_ae)
    monkeypatch.setattr(train, "fit_classifier", spy_fit)
    hp = {"encoder": (16,), "latent": 4, "head": (8,), "freeze": True, "lr": 1e-3, "weight_decay": 0.0,
          "batch": 1024}
    _, rec = grid.train_one("ae", hp, X[:800], y[:800], X[800:], y[800:], seed=0, protocol=PROT,
                            ae_cfg={"max_epochs": 2, "patience": 1}, label_frac=0.05, label_seed=1)
    n_min = np.bincount(y[:800][grid.label_subsample(y[:800], 0.05, 1)]).min()
    assert seen["ae"] == 800 and seen["clf"] == rec["n_labeled"] < 60
    assert seen["batch"] == rec["batch_used"] == n_min           # regra da tese (p. 80)


# ------------------------------------------------------------------ variantes e CV repetida
def test_run_variants_repeats_folds_seeds_and_labels(monkeypatch, one_thread):
    cond = synthetic_condition(900)
    calls = []
    real_fit = train.fit_classifier

    def spy(model, Xtr, ytr, Xval, yval, **kw):
        calls.append((len(Xtr), Xval[:3].copy(), kw["seed"]))
        return real_fit(model, Xtr, ytr, Xval, yval, **kw)

    monkeypatch.setattr(train, "fit_classifier", spy)
    hp = {"hidden": (5,), "dropout": 0.0, "batchnorm": False, "lr": 1e-3, "weight_decay": 0.0, "batch": 256}
    variants = {"a": {"kind": "mlp", "hp": hp}, "a_l010": {"kind": "mlp", "hp": hp, "label_frac": 0.1}}
    res = grid.run_variants(cond, variants, PROT, seed=0, repeats=2, inits=2, workers=0, log=lambda s: None)
    rows = res["a"]["folds"]
    assert [f["fold"] for f in rows] == list(range(6))
    assert [(f["repeat"], f["fold_in_repeat"]) for f in rows] == [(r, k) for r in range(2) for k in range(3)]
    y_dev, g_dev = cond.y[cond.dev], cond.groups[cond.dev]
    f0, f1 = grid.make_folds(y_dev, g_dev, 3, 0), grid.make_folds(y_dev, g_dev, 3, 1)
    assert not all(np.array_equal(a[1], b[1]) for a, b in zip(f0, f1))
    seeds = sorted({c[2] for c in calls})
    assert seeds == sorted({grid.task_seed(r, k, i) for r in range(2) for k in range(3) for i in range(2)})
    full = [c[0] for c in calls if c[0] > 100]
    few = [c[0] for c in calls if c[0] <= 100]
    assert len(full) == len(few) == 12
    assert res["a_l010"]["label_frac"] == 0.1 and len(rows[0]["test_score"]) == len(cond.test)


def test_run_phase2_unchanged_with_one_repeat(one_thread):
    """run_phase2 agora chama run_variants; com 1 repetição, as notas são as de treinar fold a fold à mão."""
    cfg = grid.load_config(ROOT / "configs/grid/mu0.toml")
    cfg["protocol"].update(folds=2, max_epochs=3, patience=2, final_inits=2)
    cond = synthetic_condition(700)
    hp = grid.hyperparams(cfg, "baseline", cfg["models"]["baseline"]["fixed"])
    best = {"models": {"baseline": {"combo": "x", "hp": hp, "same": True}}}
    res = grid.run_phase2(cond, best, cfg, workers=0, log=lambda s: None)["baseline"]
    X_dev, y_dev = cond.X[cond.dev], cond.y[cond.dev]
    for k, (tr, va) in enumerate(grid.make_folds(y_dev, cond.groups[cond.dev], 2, 0)):
        fits = [grid.train_one("mlp", hp, X_dev[tr], y_dev[tr], X_dev[va], y_dev[va], grid.task_seed(0, k, i),
                               {"max_epochs": 3, "patience": 2}, {}) for i in range(2)]
        i = int(np.argmax([f[1]["sp_val"] for f in fits]))
        f = res["folds"][k]
        assert f["init"] == i and "repeat" not in f
        assert np.array_equal(f["test_score"], train.predict(fits[i][0], cond.X[cond.test]))


def test_variants_toml_expands_label_fractions():
    vs = _script("variantes")
    cfg, v = vs.load_variants(ROOT / "configs/revisao/rotulos.toml")
    assert set(v) == {f"{m}_l{p:03d}" for m in ("baseline", "deep_reg", "ae", "ae_ft") for p in (1, 10, 100)}
    assert v["ae_l001"]["label_frac"] == 0.01 and v["ae_ft_l100"]["hp"]["freeze"] is False
    _, ab = vs.load_variants(ROOT / "configs/revisao/ablacao.toml")
    assert len(ab) == 14
    cfg_g = grid.load_config(ROOT / "configs/grid/mu0.toml")
    for name in ("baseline", "deep", "deep_reg"):                  # os modelos do artigo, iguais aos do grid
        assert ab[name]["hp"] == grid.hyperparams(cfg_g, name, cfg_g["models"][name]["fixed"])
    cube = [n for n in ab if n.startswith("deep") and n != "deep_z"]
    flags = {(ab[n]["hp"]["batchnorm"], ab[n]["hp"]["dropout"] > 0, ab[n]["hp"]["weight_decay"] > 0) for n in cube}
    assert len(cube) == len(flags) == 8                             # fatorial 2³ completo


# ------------------------------------------------------------------ estatística
def _scores(n=500, seed=0, ties=False):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    s = rng.normal(y * 1.2, 1.0)
    if ties:
        s = np.round(s, 1)
    return s, y


@pytest.mark.parametrize("ties", [False, True])
def test_weighted_metrics_match_unweighted(ties):
    s, y = _scores(ties=ties)
    rk = stats.Ranked(s, y)
    m = stats.model_metrics(rk, s, y, np.ones((1, len(y))), {"tight": 0.3})
    assert m["sp_max"][0] == pytest.approx(metrics.max_sp(s, y))
    assert m["auc"][0] == pytest.approx(roc_auc_score(y, s))
    pd, pf = metrics.pd_pf(s, y, 0.3)
    assert (m["pd_tight"][0], m["pf_tight"][0]) == pytest.approx((pd, pf))


def test_bootstrap_weights_equal_duplicated_data():
    s, y = _scores(300, ties=True)
    w = np.random.default_rng(1).integers(0, 3, len(y)).astype(float)
    w[:2] = 1
    rk = stats.Ranked(s, y)
    m = stats.model_metrics(rk, s, y, w[None], None)
    rep = np.repeat(np.arange(len(y)), w.astype(int))
    assert m["sp_max"][0] == pytest.approx(metrics.max_sp(s[rep], y[rep]))
    assert m["auc"][0] == pytest.approx(roc_auc_score(y[rep], s[rep]))


def test_bootstrap_models_and_pairs():
    s, y = _scores(400)
    ev = np.arange(len(y)) // 2
    noisy = [s + np.random.default_rng(k).normal(0, 2.0, len(s)) for k in range(3)]
    mr, pr = stats.bootstrap_models({"bom": [s, s, s], "ruim": noisy}, y, ev, B=300, seed=0, pairs=[("bom", "ruim")])
    sp = {r["model"]: r for r in mr if r["metric"] == "sp_max"}
    assert sp["bom"]["ci_lo"] < sp["bom"]["point"] < sp["bom"]["ci_hi"] and sp["bom"]["sd_folds"] == 0
    d = next(r for r in pr if r["metric"] == "auc")
    assert d["delta"] > 0 and d["ci_lo"] > 0 and d["p_boot"] < 0.01 and d["folds_pos"] == 3


def test_corrected_ttest_and_holm():
    d = np.array([0.01, 0.012, 0.008, 0.011, 0.009])
    t, p, se = stats.corrected_ttest(d, rho=0.25)
    assert se == pytest.approx(np.sqrt((1 / 5 + 0.25) * d.var(ddof=1)))
    pt = _script("paired_test")
    ps = [0.01, 0.04, 0.03, 0.5]
    assert np.allclose(stats.holm(ps), pt.holm(ps))
