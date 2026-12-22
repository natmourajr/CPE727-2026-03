#!/usr/bin/env python
"""Testes estatísticos pareados entre modelos.

Os modelos de uma mesma rodada são avaliados nos MESMOS clusters de teste, então a comparação é
pareada: para cada fold k, Δ_k = SP_max(A_k) − SP_max(B_k) no mesmo conjunto de teste.

Dois testes, que respondem a perguntas diferentes:

1. t pareado entre folds (5 valores de Δ_k): a diferença se repete quando o treino muda?
   Os folds compartilham ~3/4 dos dados de treino, então os Δ_k não são independentes e o teste
   tende a ser otimista (Dietterich, 1998; Nadeau e Bengio, 2003). Reportamos também a correção de
   Nadeau–Bengio (variância corrigida por 1/k + n_val/n_treino).
2. Bootstrap pareado por EVENTO no teste (B = 2000): reamostra eventos inteiros (os dois elétrons
   de um Z→ee entram juntos) e recalcula a média de Δ_k. Mede a incerteza que vem do tamanho
   finito do conjunto de teste. IC de 95 % por percentis e p bilateral.

Correção de Holm para as comparações de cada condição.

  python scripts/paired_test.py            # todas as condições principais
Saídas: results/paired/paired.csv e paired.md (copiar para relatorio/resultados/paired/).
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy import stats

from tfdl import data, train

CONDITIONS = {
    "mu0": "µ = 0, sem corte", "mu0_l0": "µ = 0, 2σ",
    "mu250_300": "µ = 250 → 300, sem corte", "mu250_300_l0": "µ = 250 → 300, 2σ",
}
COMPARISONS = [("deep_reg", "baseline"), ("deep", "baseline"), ("ae", "baseline"), ("deep_reg", "deep")]
LABELS = {"baseline": "Baseline", "deep": "DeepNN", "deep_reg": "DeepNN + Regul.", "ae": "AE + Classif."}


def test_groups(cfg):
    """Refaz a leitura da rodada para recuperar o id de evento de cada cluster de teste."""
    ds = data.select(data.load_signal_background(cfg["sig"], cfg["bkg"], rings=cfg.get("rings", "std")), et_min=cfg["et_min"])
    if cfg.get("test_sig"):
        te = data.select(data.load_signal_background(cfg["test_sig"], cfg["test_bkg"], rings=cfg.get("rings", "std")),
                         et_min=cfg["et_min"])
        return te.group + (np.int64(1) << 52), te.label, len(ds)
    _, test = train.split_test(ds.label, ds.group, seed=cfg["seed"])
    return ds.group[test], ds.label[test], None


def weighted_max_sp(order, y, w):
    """SP máximo com pesos por cluster (w = nº de vezes que o evento saiu no bootstrap)."""
    ys, ws = y[order], w[order]
    ps, pb = np.cumsum(ws * ys), np.cumsum(ws * (1 - ys))
    pd, pf = ps / ps[-1], pb / pb[-1]
    return np.sqrt(np.sqrt(pd * (1 - pf)) * (pd + 1 - pf) / 2).max()


def holm(pvals):
    p = np.asarray(pvals, float); m = len(p); order = np.argsort(p)
    adj = np.empty(m); run = 0.0
    for i, j in enumerate(order):
        run = max(run, (m - i) * p[j]); adj[j] = min(run, 1.0)
    return adj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="results/paired")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=12345)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    rows = []
    for cond, cond_label in CONDITIONS.items():
        rdir = Path(a.results) / cond
        cfg = json.loads((rdir / "config.json").read_text())
        sc = np.load(rdir / "scores.npz")
        y = sc["y_test"]
        groups, y_check, _ = test_groups(cfg)
        assert np.array_equal(y, y_check), f"{cond}: rótulos do teste não batem com a rodada original"
        _, ev = np.unique(groups, return_inverse=True)
        n_ev, folds = ev.max() + 1, cfg["folds"]
        n_dev = cfg["n_sig"] + cfg["n_bkg"] - cfg["n_test"]
        rho = 1 / folds / (1 - 1 / folds)               # n_val / n_treino no k-fold interno
        orders = {m: [np.argsort(-sc[f"{m}_fold{k}"]) for k in range(folds)] for m in LABELS}
        ones = np.ones(len(y))
        sp = {m: np.array([weighted_max_sp(orders[m][k], y, ones) for k in range(folds)]) for m in LABELS}
        boot = {c: np.empty(a.boot) for c in COMPARISONS}
        for b in range(a.boot):
            w = np.bincount(rng.integers(0, n_ev, n_ev), minlength=n_ev)[ev].astype(float)
            spb = {m: np.mean([weighted_max_sp(orders[m][k], y, w) for k in range(folds)]) for m in LABELS}
            for (A, B) in COMPARISONS:
                boot[(A, B)][b] = spb[A] - spb[B]
        cond_rows = []
        for (A, B) in COMPARISONS:
            d = sp[A] - sp[B]
            t, p_t = stats.ttest_rel(sp[A], sp[B])
            se_nb = np.sqrt((1 / folds + rho) * d.var(ddof=1))
            p_nb = 2 * stats.t.sf(abs(d.mean()) / se_nb, folds - 1)
            bs = boot[(A, B)]
            p_boot = min(1.0, 2 * min((bs <= 0).mean(), (bs >= 0).mean()))
            p_boot = max(p_boot, 1 / a.boot)
            cond_rows.append({"cond": cond, "cond_label": cond_label, "A": A, "B": B,
                              "delta_mean": d.mean(), "delta_sd": d.std(ddof=1),
                              "folds_pos": int((d > 0).sum()), "p_t": p_t, "p_nb": p_nb,
                              "ci_lo": np.percentile(bs, 2.5), "ci_hi": np.percentile(bs, 97.5),
                              "p_boot": p_boot, "n_events": int(n_ev), "n_test": int(len(y)), "n_dev": n_dev})
        for key in ("p_t", "p_nb", "p_boot"):
            for r, adj in zip(cond_rows, holm([r[key] for r in cond_rows])):
                r[key + "_holm"] = adj
        rows += cond_rows
        print(f"{cond}: {n_ev} eventos, {len(y)} clusters de teste")

    with open(out / "paired.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
    md = ["| Condição | Comparação | ΔSP (pontos) | folds com Δ > 0 | p (t pareado, Holm) | p (Nadeau–Bengio, Holm) | "
          "IC 95 % bootstrap por evento | p (bootstrap, Holm) |", "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['cond_label']} | {LABELS[r['A']]} − {LABELS[r['B']]} | {100 * r['delta_mean']:+.2f} ± "
                  f"{100 * r['delta_sd']:.2f} | {r['folds_pos']}/5 | {r['p_t_holm']:.1e} | {r['p_nb_holm']:.1e} | "
                  f"[{100 * r['ci_lo']:+.2f}; {100 * r['ci_hi']:+.2f}] | {r['p_boot_holm']:.1e} |")
    (out / "paired.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
