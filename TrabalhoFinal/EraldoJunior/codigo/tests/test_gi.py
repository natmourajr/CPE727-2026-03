import numpy as np
import pytest

from tfdl import gi


@pytest.fixture
def pdfs():
    x = np.linspace(-3, 3, 40)
    p1 = np.exp(-0.5 * (x + 0.5) ** 2); p1 /= p1.sum()
    p2 = np.exp(-0.5 * ((x - 0.5) / 1.3) ** 2); p2 /= p2.sum()
    return x, p1, p2


def test_endpoints(pdfs):
    _, p1, p2 = pdfs
    assert gi.project(p1, p1, p2)["t"] == pytest.approx(0.0, abs=1e-3)
    assert gi.project(p2, p1, p2)["t"] == pytest.approx(1.0, abs=1e-3)
    assert gi.project(p1, p1, p2)["kl"] == pytest.approx(0.0, abs=1e-9)


def test_point_on_curve(pdfs):
    _, p1, p2 = pdfs
    q = gi.exp_connection(p1, p2, 0.3)[0]
    r = gi.project(q, p1, p2)
    assert r["t"] == pytest.approx(0.3, abs=2e-3)
    assert r["kl"] == pytest.approx(0.0, abs=1e-6)


def test_interior_projection_is_orthogonal(pdfs):
    """Com D_KL(q‖p_t), o mínimo interior satisfaz Σ(p_t−q)u = 0 ⇒ β = 90°."""
    x, p1, p2 = pdfs
    q = gi.exp_connection(p1, p2, 0.5)[0] * (1 + 0.4 * np.sin(3 * x)); q /= q.sum()
    r = gi.project(q, p1, p2, n_grid=20001)
    assert 0 < r["t"] < 1 and r["kl"] > 1e-4
    assert r["beta"] == pytest.approx(90.0, abs=0.5)


def test_boundary_projection_not_orthogonal(pdfs):
    x, p1, p2 = pdfs
    q = np.exp(-0.5 * ((x - 1.5) / 1.3) ** 2); q /= q.sum()   # "além" do Loose
    r = gi.project(q, p1, p2)
    assert r["t"] == 1.0
    assert abs(r["beta"] - 90) > 5


def test_reverse_order_orthogonal_only_to_first_order(pdfs):
    """D_KL(p_t‖q): β ≈ 90° para desvio pequeno, mas não exatamente para desvio grande."""
    x, p1, p2 = pdfs
    base = gi.exp_connection(p1, p2, 0.5)[0]
    small = base * (1 + 0.1 * np.sin(3 * x)); small /= small.sum()
    big = base * np.exp(1.5 * np.sin(3 * x)); big /= big.sum()
    r_small = gi.project(small, p1, p2, n_grid=20001, kl_order="pq")
    r_big = gi.project(big, p1, p2, n_grid=20001, kl_order="pq")
    r_big_qp = gi.project(big, p1, p2, n_grid=20001, kl_order="qp")
    assert r_small["beta"] == pytest.approx(90.0, abs=0.5)
    assert abs(r_big["beta"] - 90) > abs(r_big_qp["beta"] - 90)


def test_common_binning_respects_nmin():
    rng = np.random.default_rng(0)
    a, b = rng.normal(0, 1, 3000), rng.normal(0.5, 1.2, 800)
    edges = gi.common_binning([a, b], n_min=30)
    for s in (a, b):
        assert np.histogram(s, edges)[0].min() >= 30
    assert np.isinf(edges[0]) and np.isinf(edges[-1])
