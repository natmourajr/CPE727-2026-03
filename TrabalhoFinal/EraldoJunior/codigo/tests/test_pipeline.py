import numpy as np
import pytest

from tfdl import gi, metrics, train


def synthetic(n=3000, seed=0):
    """Anéis sintéticos: sinal concentra energia nos primeiros anéis de cada camada."""
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    prof = np.exp(-np.arange(100) / np.where(y[:, None] == 1, 4.0, 12.0))
    X = (prof * rng.lognormal(0, 0.3, (n, 100))).astype(np.float32)
    X /= np.abs(X).sum(1, keepdims=True)
    groups = np.arange(n) // 2
    return X, y.astype(np.int64), groups


def test_sp_index():
    assert metrics.sp_index(1.0, 0.0) == pytest.approx(1.0)
    assert metrics.sp_index(0.5, 0.5) < 0.6


def test_max_sp_constant_or_nan_score_is_not_perfect():
    y = np.r_[np.ones(60), np.zeros(40)]                  # ordenado por rótulo, como a validação
    assert metrics.max_sp(np.full(100, 0.5), y) < 0.75    # empate total: só o limiar "aprova todos"
    assert metrics.max_sp(np.full(100, np.nan), y) == 0.0
    assert metrics.max_sp(np.r_[np.ones(60), np.zeros(40)], y) == pytest.approx(1.0)


def test_fit_classifier_diverged_raises_clear_error():
    X, y, _ = synthetic(200)
    model = train.build("baseline", X.shape[1])
    with pytest.raises(RuntimeError, match="score finito"):
        train.fit_classifier(model, np.full_like(X, np.nan), y, np.full_like(X, np.nan), y, max_epochs=2)


def test_threshold_hits_target_pd():
    s = np.random.default_rng(1).random(10000)
    thr = metrics.threshold_for_pd(s, 0.95)
    assert (s >= thr).mean() == pytest.approx(0.95, abs=1e-3)


@pytest.mark.parametrize("name", ["baseline", "deep_reg", "ae", "ae32", "ae_ft", "ae32_ft"])
def test_kfold_smoke(name):
    X, y, g = synthetic()
    res = train.run_kfold(X, y, g, name, n_folds=3, n_inits=1, max_epochs=15, patience=5)
    summ = train.summarize(res, "val")
    assert summ["tight_pd"][0] == pytest.approx(0.90, abs=0.03)
    assert summ["sp_max"][0] > 0.8          # problema sintético fácil


def test_distortion_study_reference_endpoints():
    X, y, g = synthetic(6000)
    res = train.run_kfold(X, y, g, "baseline", n_folds=2, n_inits=1, max_epochs=10, patience=5)
    f = res["folds"][0]
    te = res["test_idx"]
    var = X[te, 0]                                   # "shower shape" de teste: fração no 1º anel
    rows = gi.distortion_study(f["test_score"], f["thresholds"],
                               {"baseline": (f["test_score"], f["thresholds"])}, var, y[te], n_min=20)
    t = {r["op"]: r["t"] for r in rows}
    assert t["tight"] == pytest.approx(0.0, abs=1e-3) and t["loose"] == pytest.approx(1.0, abs=1e-3)
