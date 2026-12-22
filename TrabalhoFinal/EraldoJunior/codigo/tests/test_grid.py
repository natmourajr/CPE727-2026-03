"""Testes do grid search (src/tfdl/grid.py): grades, equivalência com o protocolo atual e isolamento do teste."""
import copy
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from tfdl import grid, metrics, models, train

ROOT = Path(__file__).resolve().parents[1]
CONDITIONS = ["mu0", "mu0_l0", "mu250_300", "mu250_300_l0"]


def synthetic(n=1200, seed=0):
    """Anéis sintéticos (como em test_pipeline): sinal concentra energia nos primeiros anéis."""
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    prof = np.exp(-np.arange(100) / np.where(y[:, None] == 1, 4.0, 12.0))
    X = (prof * rng.lognormal(0, 0.3, (n, 100))).astype(np.float32)
    X /= np.abs(X).sum(1, keepdims=True)
    return X, y.astype(np.int64), np.arange(n) // 2


def synthetic_condition(n=1200, seed=0):
    X, y, g = synthetic(n, seed)
    dev, test = train.split_test(y, g, seed=0)
    return grid.Condition(X, y, g, dev, test, ds=None, meta={})


def tiny_cfg(folds=3, max_epochs=3):
    """Configuração real (grids.toml), com treinos curtíssimos."""
    cfg = grid.load_config(ROOT / "configs/grid/mu0.toml")
    cfg["protocol"].update(folds=folds, max_epochs=max_epochs, patience=2, final_inits=2)
    cfg["ae_pretrain"].update(max_epochs=2, patience=1)
    return cfg


@pytest.fixture
def one_thread():
    n = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(n)


# ------------------------------------------------------------------ grades e configuração atual
@pytest.mark.parametrize("cond", CONDITIONS)
def test_grid_sizes_and_fixed_inside(cond):
    cfg = grid.load_config(ROOT / f"configs/grid/{cond}.toml")
    sizes = {n: len(grid.combos(m)) for n, m in cfg["models"].items()}
    assert sizes == {"baseline": 6, "deep": 12, "deep_reg": 27, "ae": 16}
    for m in cfg["models"].values():
        ids = [grid.combo_id(c, m["grid"]) for c in grid.combos(m)]
        assert len(set(ids)) == len(ids)
        assert grid.combo_id(m["fixed"], m["grid"]) in ids
    assert cfg["protocol"]["folds"] == 5 and cfg["protocol"]["final_inits"] == 3
    assert cfg["data"]["rings"] == ("l0" if cond.endswith("l0") else "std")
    assert bool(cfg["data"]["test_sig"]) == cond.startswith("mu250")


def test_fixed_combos_reproduce_current_models():
    """A combinação 'atual' de cada grade é a rede e o treino de models.MODELS / TRAIN_CFG."""
    cfg = grid.load_config(ROOT / "configs/grid/mu0.toml")
    expected_params = {"baseline": 511, "deep": 23297, "deep_reg": 23745}
    for name in ("baseline", "deep", "deep_reg"):
        m = cfg["models"][name]
        hp = grid.hyperparams(cfg, name, m["fixed"])
        torch.manual_seed(7)
        ours = grid.build_model("mlp", hp, 100, seed=7)
        torch.manual_seed(7)
        theirs = models.MODELS[name](100)
        assert repr(ours) == repr(theirs)
        sd_a, sd_b = ours.state_dict(), theirs.state_dict()
        assert all(torch.equal(sd_a[k], sd_b[k]) for k in sd_b)
        assert grid.count_params(ours)[0] == expected_params[name]
        assert hp["lr"] == models.TRAIN_CFG[name]["lr"]
        assert hp["weight_decay"] == models.TRAIN_CFG[name]["weight_decay"]
        assert hp["batch"] == 1024
    m = cfg["models"]["ae"]
    hp = grid.hyperparams(cfg, "ae", m["fixed"])
    assert (hp["latent"], hp["freeze"]) == models.AE_VARIANTS["ae"]
    assert grid.n_params_of("ae", hp) == (8969, 161)


def test_new_ae_parameters_keep_default_network():
    """hidden/head novos, com padrão: a rede padrão é a de antes (mesmas camadas, mesma ordem de sorteio)."""
    torch.manual_seed(3)
    ae = models.AutoEncoder(100, 8)
    torch.manual_seed(3)
    enc, dec = models.mlp([100, 64, 32, 8]), models.mlp([8, 32, 64, 100])
    for a, b in ((ae.encoder, enc), (ae.decoder, dec)):
        assert repr(a) == repr(b)
        assert all(torch.equal(x, y) for x, y in zip(a.state_dict().values(), b.state_dict().values()))
    torch.manual_seed(4)
    head = models.AEClassifier(ae, 8).head
    torch.manual_seed(4)
    assert all(torch.equal(x, y) for x, y in zip(head.state_dict().values(), models.mlp([8, 16, 1]).state_dict().values()))


# ------------------------------------------------------------------ mesmos folds e mesmo teste de run_kfold
def test_folds_and_test_identical_to_run_kfold(monkeypatch):
    X, y, g = synthetic(1500)
    seen = []

    def spy(model, Xtr, ytr, Xval, yval, **kw):
        seen.append((Xtr.copy(), Xval.copy()))
        return model, 0.5, [0.5]

    monkeypatch.setattr(train, "fit_classifier", spy)
    res = train.run_kfold(X, y, g, "baseline", n_folds=5, n_inits=1, seed=0)
    dev, test = train.split_test(y, g, seed=0)
    assert np.array_equal(res["dev_idx"], dev) and np.array_equal(res["test_idx"], test)
    folds = grid.make_folds(y[dev], g[dev], 5, 0)
    assert len(folds) == len(seen) == 5
    for (tr, va), (Xtr, Xval) in zip(folds, seen):
        assert np.array_equal(X[dev][tr], Xtr) and np.array_equal(X[dev][va], Xval)

    # teste independente (250 → 300): run_kfold recebe o split pronto; os folds continuam os mesmos
    split = (np.arange(1000), np.arange(1000, 1500))
    seen.clear()
    train.run_kfold(X, y, g, "baseline", n_folds=5, n_inits=1, seed=0, test_split=split)
    for (tr, va), (_, Xval) in zip(grid.make_folds(y[:1000], g[:1000], 5, 0), seen):
        assert np.array_equal(X[:1000][va], Xval)


def test_task_seeds_match_run_kfold():
    assert [grid.task_seed(0, k, i) for k in range(2) for i in range(3)] == [0, 1, 2, 10, 11, 12]


# ------------------------------------------------------------------ fase 1 não usa o teste
def test_phase1_never_touches_test_set(monkeypatch, one_thread):
    cfg = tiny_cfg()
    cond = synthetic_condition()
    real_fit = train.fit_classifier
    rows_seen = []

    def guard(model, Xtr, ytr, Xval, yval, **kw):
        assert np.isfinite(Xtr).all() and np.isfinite(Xval).all(), "linha do teste chegou ao treino"
        rows_seen.append(len(Xtr) + len(Xval))
        return real_fit(model, Xtr, ytr, Xval, yval, **kw)

    monkeypatch.setattr(train, "fit_classifier", guard)
    kw = dict(models=["baseline", "deep_reg", "ae"], limit_combos=2, workers=0, log=lambda s: None)

    poisoned = copy.deepcopy(cond)
    poisoned.X = cond.X.copy()
    poisoned.X[cond.test] = np.nan            # se o teste fosse usado, o treino ou o SP quebrariam
    poisoned.y = cond.y.copy()
    poisoned.y[cond.test] = 7
    runs_a = grid.run_phase1_condition(poisoned, cfg, **kw)
    assert set(rows_seen) == {len(cond.dev)}
    assert all(np.isfinite(r["sp_val"]) and 0 < r["sp_val"] <= 1 for r in runs_a)

    other = copy.deepcopy(cond)               # teste trocado por outro qualquer: a fase 1 não muda
    other.X = cond.X.copy()
    other.X[cond.test] = np.random.default_rng(9).random((len(cond.test), 100), dtype=np.float32)
    runs_b = grid.run_phase1_condition(other, cfg, **kw)
    key = lambda r: r["key"]  # noqa: E731
    assert [r["sp_val"] for r in sorted(runs_a, key=key)] == [r["sp_val"] for r in sorted(runs_b, key=key)]


def test_phase1_parallel_equals_serial(one_thread, tmp_path):
    cfg = tiny_cfg(folds=2)
    cond = synthetic_condition(800)
    kw = dict(models=["baseline", "deep"], limit_combos=2, log=lambda s: None)
    serial = grid.run_phase1_condition(cond, cfg, workers=0, **kw)
    par = grid.run_phase1_condition(cond, cfg, workers=2, progress=tmp_path / "p.jsonl", **kw)
    key = lambda r: r["key"]  # noqa: E731
    assert [r["sp_val"] for r in sorted(serial, key=key)] == [r["sp_val"] for r in sorted(par, key=key)]
    # retomada: tudo já está no .jsonl, nada é retreinado
    again = grid.run_phase1_condition(cond, cfg, workers=2, progress=tmp_path / "p.jsonl", **kw)
    assert len(again) == len(par) and len((tmp_path / "p.jsonl").read_text().splitlines()) == len(par)


# ------------------------------------------------------------------ regra de escolha
def test_choose_one_standard_error_rule():
    """EP = desvio / √k: com desvio 0,010 e k = 5, a margem é 0,00447 (não 0,010, que seria 1 desvio)."""
    rows = [{"combo": "grande", "sp_val_mean": 0.9600, "sp_val_sd": 0.010, "n_params": 50000, "n_folds": 5},
            {"combo": "media", "sp_val_mean": 0.9570, "sp_val_sd": 0.004, "n_params": 9000, "n_folds": 5},
            {"combo": "pequena", "sp_val_mean": 0.9520, "sp_val_sd": 0.004, "n_params": 600, "n_folds": 5}]
    rule, top, info = grid.choose(rows, tie_se=1.0)
    assert info["top_se"] == pytest.approx(0.010 / np.sqrt(5))
    assert info["threshold"] == pytest.approx(0.9600 - 0.010 / np.sqrt(5))
    assert top["combo"] == "grande" and info["tied"] == ["grande", "media"]
    assert rule["combo"] == "media"            # com 1 desvio, "pequena" (0,952 ≥ 0,950) teria entrado e vencido
    same = [dict(r, n_params=100) for r in rows]          # mesmo nº de parâmetros: a regra fica com a maior média
    assert grid.choose(same)[0]["combo"] == "grande"


def test_select_best_records_both_choices():
    cfg = grid.load_config(ROOT / "configs/grid/mu0.toml")
    m = cfg["models"]["baseline"]
    rows = []
    for i, c in enumerate(grid.combos(m)):
        cid = grid.combo_id(c, m["grid"])
        rows.append({"model": "baseline", "combo": cid, "is_fixed": cid == grid.combo_id(m["fixed"], m["grid"]),
                     "n_params": 511 + i, "n_folds": 5, "sp_val_mean": 0.94 + 0.001 * i, "sp_val_sd": 0.003,
                     "hp": grid.hyperparams(cfg, "baseline", c)})
    b = grid.select_best(rows, cfg)["models"]["baseline"]
    assert b["top_combo"] == rows[-1]["combo"] and b["combo"] != b["top_combo"] and not b["same"]
    assert b["n_params"] < b["top_n_params"]
    v = grid.final_variants({"models": {"baseline": b}})
    assert set(v) == {"baseline", "baseline_top"} and v["baseline_top"][1] == b["top_combo"]


# ------------------------------------------------------------------ fase 2
def test_phase2_protocol_and_outputs(tmp_path, one_thread):
    cfg = tiny_cfg(max_epochs=8)
    cond = synthetic_condition(1500)
    names = ["baseline", "ae"]
    runs = grid.run_phase1_condition(cond, cfg, models=names, limit_combos=2, workers=0, log=lambda s: None)
    rows = grid.summarize_grid(runs, cfg)
    best = grid.select_best(rows, cfg)
    grid.write_grid(tmp_path, rows, best)
    assert set(json.loads((tmp_path / "best.json").read_text())["models"]) == set(names)

    # força escolhas diferentes no baseline, para exercitar o retreino das duas
    b = best["models"]["baseline"]
    other = next(r for r in rows if r["model"] == "baseline" and r["combo"] != b["combo"])
    b.update(top_combo=other["combo"], top_hp=other["hp"], same=False)
    best["models"]["ae"]["same"] = True
    res = grid.run_phase2(cond, best, cfg, workers=0, log=lambda s: None)
    assert set(res) == {"baseline", "baseline_top", "ae"}
    assert res["baseline"]["combo"] == b["combo"] and res["baseline_top"]["combo"] == other["combo"]
    for n in res:
        for f in res[n]["folds"]:
            sps = [r["sp_val"] for r in f["inits"]]
            assert f["init"] == int(np.argmax(sps)) and f["sp_val_max"] == max(sps)
            assert len(f["test_score"]) == len(cond.test)
            assert f["val"]["tight"]["pd"] == pytest.approx(0.90, abs=0.03)
        assert train.summarize(res[n], "test")["sp_max"][0] > 0.7

    cond.ds = type("DS", (), {"ss": {v: np.zeros(len(cond.y)) for v in ("eratio", "reta", "rhad")},
                              "et": np.zeros(len(cond.y)), "eta": np.zeros(len(cond.y))})()
    cond.meta = {"n_sig": int(cond.y.sum()), "n_bkg": int((cond.y == 0).sum()), "n_test": len(cond.test)}
    grid.write_final(tmp_path, cond, res, cfg, best)
    z = np.load(tmp_path / "scores.npz")
    assert {f"{n}_fold{k}" for n in names + ["baseline_top"] for k in range(3)} <= set(z.files)
    assert np.array_equal(z["test_idx"], cond.test) and np.array_equal(z["y_test"], cond.y[cond.test])
    conf = json.loads((tmp_path / "config.json").read_text())
    for k in ("sig", "bkg", "rings", "et_min", "seed", "folds", "n_sig", "n_bkg", "n_test", "test_sig"):
        assert k in conf                       # chaves que scripts/paired_test.py lê
    md = (tmp_path / "table.md").read_text()
    assert md.count("| test |") == 3 and "Baseline (MLP 5, Micael) (maior média) | test" in md
    assert metrics.max_sp(z["baseline_fold0"], z["y_test"]) == pytest.approx(res["baseline"]["folds"][0]["sp_test_max"])


def test_phase2_parallel_equals_serial(one_thread):
    """A fase 2 em processos devolve as mesmas notas de teste que no próprio processo (redes viajam em bytes)."""
    cfg = tiny_cfg(folds=2, max_epochs=4)
    cond = synthetic_condition(800)
    names = ["baseline", "deep_reg"]
    runs = grid.run_phase1_condition(cond, cfg, models=names, limit_combos=2, workers=0, log=lambda s: None)
    best = grid.select_best(grid.summarize_grid(runs, cfg), cfg)
    b = best["models"]["deep_reg"]
    other = next(r for r in grid.summarize_grid(runs, cfg) if r["model"] == "deep_reg" and r["combo"] != b["combo"])
    b.update(top_combo=other["combo"], top_hp=other["hp"], same=False)
    serial = grid.run_phase2(cond, best, cfg, workers=0, log=lambda s: None)
    par = grid.run_phase2(cond, best, cfg, workers=2, log=lambda s: None)
    assert set(serial) == set(par) == {"baseline", "deep_reg", "deep_reg_top"}
    for n in serial:
        for fs, fp in zip(serial[n]["folds"], par[n]["folds"]):
            assert fs["init"] == fp["init"] and np.array_equal(fs["test_score"], fp["test_score"])
