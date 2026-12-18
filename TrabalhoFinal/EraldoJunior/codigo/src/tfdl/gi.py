"""Geometria da informação não paramétrica, como no trabalho do Micael (tese cap. 4 e seção 6.4–6.5).

Ideia: as pdfs de uma shower shape entre os candidatos aprovados pelo modelo de referência em
dois pontos de operação extremos (p1 = Tight, p2 = Loose) definem uma curva, a conexão
exponencial  p_t ∝ p1^(1-t) · p2^t,  t ∈ [0, 1]  (Eq. 4.17). A pdf q de outro modelo (ou outro
ponto de operação) é projetada nessa curva:

  * t0 = argmin_t D_KL(q ‖ p_t)       → "onde" q cai ao longo da curva de referência;
  * D_KL(q ‖ p_t0)                    → o quanto de q a curva NÃO explica (resíduo);
  * β = ângulo, na métrica de Fisher em p_t0, entre o vetor tangente da curva
        (u = ln p2 − ln p1) e o desvio v = p_t0 − q   (Eqs. 4.20–4.22).

Observação importante (derivada aqui, verificada em tests/test_gi.py): com a ordem D_KL(q ‖ p_t),
a condição de mínimo interior é exatamente Σ (p_t0 − q)·u = 0, ou seja, β = 90°. Com a ordem
invertida (kl_order="pq"), a condição é Cov_{p_t}(u, ln p_t/q) = 0, que dá β ≈ 90° em primeira
ordem (ln p_t/q ≈ (p_t − q)/p_t) e só se afasta de 90° para desvios grandes. Consequência: no
interior da curva, β ≈ 90° quase por construção; β é informativo sobretudo quando o mínimo cai na
borda (t0 = 0 ou 1). Isso bate com a tese: o único ângulo > 90° citado é o de R_η no Loose, com
t = 1,0. Por isso o resíduo D_KL(q ‖ p_t0) é reportado junto, como medida do desvio que a curva
não explica. As duas ordens estão implementadas porque a tese não deixa explícita qual usou.

Estimação das pdfs (Algoritmo 1, p. 85–87): histograma fino num suporte comum, fusão adaptativa de
bins até cada bin ter ≥ N_min contagens em TODAS as distribuições comparadas, normalização.
"""
from __future__ import annotations

import numpy as np

EPS = 1e-12


def common_binning(samples, n_fine=200, n_min=30, q_range=(0.001, 0.999)):
    """Bordas comuns: começa com n_fine bins no intervalo de quantis do conjunto e funde bins
    vizinhos, da esquerda para a direita, até que cada bin tenha ≥ n_min contagens em todas as
    amostras. O resto final é fundido ao último bin. Os extremos viram ±inf (caudas incluídas)."""
    pooled = np.concatenate(samples)
    lo, hi = np.quantile(pooled, q_range)
    if hi <= lo:
        hi = lo + 1e-6
    fine = np.linspace(lo, hi, n_fine + 1)
    fine[0], fine[-1] = -np.inf, np.inf
    counts = np.stack([np.histogram(s, fine)[0] for s in samples])     # (n_amostras, n_fine)
    edges, acc = [fine[0]], np.zeros(len(samples))
    for j in range(n_fine):
        acc += counts[:, j]
        if acc.min() >= n_min:
            edges.append(fine[j + 1])
            acc[:] = 0
    if acc.any():                      # sobra na cauda direita: funde com o último bin
        if len(edges) > 1:
            edges.pop()
        edges.append(np.inf)
    edges[-1] = np.inf
    if len(edges) < 3:
        raise ValueError("amostras pequenas demais para n_min; reduza n_min ou junte mais dados")
    return np.array(edges)


def pmf(sample, edges):
    c = np.histogram(sample, edges)[0].astype(float)
    return c / c.sum()


def exp_connection(p1, p2, t):
    """Conexão exponencial p_t ∝ p1^(1-t) p2^t. Aceita t escalar ou vetor (devolve (len(t), bins))."""
    t = np.atleast_1d(t)[:, None]
    logp = (1 - t) * np.log(p1 + EPS) + t * np.log(p2 + EPS)
    logp -= logp.max(1, keepdims=True)
    p = np.exp(logp)
    return p / p.sum(1, keepdims=True)


def kl(p, q):
    """D_KL(p ‖ q) para pmfs; aceita q com shape (n, bins)."""
    return np.sum(p * (np.log(p + EPS) - np.log(q + EPS)), axis=-1)


def fisher_angle(u_log, v_dens, p):
    """Ângulo (graus) entre o tangente da e-geodésica (em coordenadas log, u) e um deslocamento em
    densidade (v), ambos no ponto p, com a métrica de Fisher. Converte u para a representação de
    densidade: u_m = p·(u − E_p[u]); então ⟨a, b⟩_F = Σ a b / p."""
    u_m = p * (u_log - np.sum(p * u_log))
    ip = lambda a, b: np.sum(a * b / (p + EPS))
    den = np.sqrt(ip(u_m, u_m) * ip(v_dens, v_dens))
    if den == 0:
        return 90.0
    return float(np.degrees(np.arccos(np.clip(ip(u_m, v_dens) / den, -1, 1))))


def project(q, p1, p2, n_grid=1001, kl_order="qp"):
    """Projeta q na conexão exponencial p1→p2. Devolve dict com t0, D_KL residual e ângulo β.

    kl_order="qp": minimiza D_KL(q ‖ p_t) (padrão; β = 90° no interior por construção).
    kl_order="pq": minimiza D_KL(p_t ‖ q).
    """
    ts = np.linspace(0, 1, n_grid)
    curve = exp_connection(p1, p2, ts)
    d = kl(q, curve) if kl_order == "qp" else np.array([kl(c, q) for c in curve])
    d = np.maximum(d, 0.0)                       # remove ruído numérico negativo (~1e-17)
    u = np.log(p2 + EPS) - np.log(p1 + EPS)
    # Curva degenerada: p1 ≈ p2 (ex.: poucos eventos), a D_KL não varia com t e t/β não têm sentido.
    if kl(p1, p2[None])[0] < 1e-8 or np.ptp(d) < 1e-10:
        return {"t": np.nan, "kl": float(d.min()), "beta": np.nan, "kl_profile": d, "t_grid": ts,
                "degenerate": True}
    i = int(np.argmin(d))
    pt = curve[i]
    v = pt - q
    # Se q está sobre a curva (desvio nulo), o ângulo não é definido.
    beta = np.nan if np.sum(v * v / (pt + EPS)) < 1e-10 else fisher_angle(u, v, pt)
    return {"t": float(ts[i]), "kl": float(d[i]), "beta": beta, "kl_profile": d, "t_grid": ts,
            "degenerate": False}


def approved(score, thr):
    return score >= thr


def distortion_study(ref_scores, ref_thr, cand, var, y, n_min=30, n_fine=200, kl_order="qp",
                     signal_only=True):
    """Estudo completo para uma variável.

    ref_scores/ref_thr: scores do modelo de referência e seus limiares {tight, medium, loose}.
    cand: {nome: (scores, limiares)} dos modelos a comparar (inclua a própria referência em medium).
    var: valores da shower shape por candidato; y: rótulos (1 = sinal).
    Devolve linhas {modelo, op, t, kl, beta}.
    """
    base = (y == 1) if signal_only else np.ones_like(y, bool)
    pick = lambda s, thr: var[base & approved(s, thr)]
    p1_s, p2_s = pick(ref_scores, ref_thr["tight"]), pick(ref_scores, ref_thr["loose"])
    cand_s = {(m, op): pick(s, thr[op]) for m, (s, thr) in cand.items() for op in thr}
    edges = common_binning([p1_s, p2_s, *cand_s.values()], n_fine=n_fine, n_min=n_min)
    p1, p2 = pmf(p1_s, edges), pmf(p2_s, edges)
    rows = []
    for (m, op), s in cand_s.items():
        r = project(pmf(s, edges), p1, p2, kl_order=kl_order)
        rows.append({"model": m, "op": op, "t": r["t"], "kl": r["kl"], "beta": r["beta"],
                     "degenerate": r["degenerate"], "n": len(s), "bins": len(edges) - 1})
    return rows
