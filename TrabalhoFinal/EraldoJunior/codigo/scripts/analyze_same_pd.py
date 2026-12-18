#!/usr/bin/env python
"""Compara os modelos no MESMO P_D, recalibrando os limiares no próprio conjunto de teste.

Por quê: em run_experiments.py os limiares vêm da validação. Quando o teste tem outro <mu>, cada modelo
acaba num P_D diferente, e os P_F (e os t da GI) deixam de ser comparáveis entre linhas. Aqui, cada
modelo/fold é levado exatamente a P_D = 90/95/99 % no teste.

Isto é um DIAGNÓSTICO da capacidade de separação, não um ponto de operação utilizável: num experimento
real não se pode ajustar o limiar olhando o teste. Não treina nada; lê o scores.npz de cada pasta.

Uso:
  python scripts/analyze_same_pd.py results/mu0 results/mu0_l0 results/mu250_300 results/mu250_300_l0

Saídas em cada pasta:
  table_same_pd.md / .csv     P_D, P_F e SP por ponto de operação, média ± desvio entre folds
  gi_same_pd.csv              t, D_KL residual e β por modelo/ponto/variável/fold
  gi_same_pd_summary.md       média ± desvio de t, D_KL e β
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from tfdl import data, gi, metrics

MODELS = {"baseline": "Baseline (MLP 5, Micael)", "deep": "DeepNN", "deep_reg": "DeepNN + Regul.",
          "ae": "AutoEncoder + Classificador"}
N_FOLDS = 5


def ms(values):
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    if not len(v):
        return np.nan, np.nan
    return v.mean(), (v.std(ddof=1) if len(v) > 1 else 0.0)


def analyze(folder: Path, n_min: int, kl_order: str):
    z = np.load(folder / "scores.npz")
    y = z["y_test"]
    tabs = {(m, k): metrics.operating_point_table(z[f"{m}_fold{k}"], y) for m in MODELS for k in range(N_FOLDS)}

    rows, md = [], ["| Modelo | Tight P_F | Medium P_F | Loose P_F | Tight SP | Medium SP | Loose SP |",
                    "|---|---|---|---|---|---|---|"]
    for m, label in MODELS.items():
        row = {"model": m}
        cells_pf, cells_sp = [], []
        for op in metrics.OPERATING_POINTS:
            for q in ("pd", "pf", "sp"):
                mean, std = ms([tabs[m, k][0][op][q] for k in range(N_FOLDS)])
                row[f"{op}_{q}"] = f"{mean:.5f}±{std:.5f}"
                if q == "pf":
                    cells_pf.append(f"{mean * 100:.2f} ± {std * 100:.2f}")
                if q == "sp":
                    cells_sp.append(f"{mean * 100:.2f} ± {std * 100:.2f}")
        rows.append(row)
        md.append(f"| {label} | " + " | ".join(cells_pf + cells_sp) + " |")
    with open(folder / "table_same_pd.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    (folder / "table_same_pd.md").write_text("\n".join(md) + "\n")

    gi_rows = []
    for var in data.SHOWER_SHAPES:
        for k in range(N_FOLDS):
            cand = {m: (z[f"{m}_fold{k}"], tabs[m, k][1]) for m in MODELS}
            gi_rows += [{"var": var, "fold": k, **r}
                        for r in gi.distortion_study(*cand["baseline"], cand, z[f"ss_{var}"], y,
                                                     n_min=n_min, kl_order=kl_order)]
    with open(folder / "gi_same_pd.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=gi_rows[0].keys())
        w.writeheader()
        w.writerows(gi_rows)
    md = ["| Variável | Modelo | Ponto | t | D_KL residual | β (°) | folds degenerados |", "|---|---|---|---|---|---|---|"]
    for var in data.SHOWER_SHAPES:
        for m, label in MODELS.items():
            for op in metrics.OPERATING_POINTS:
                sel = [r for r in gi_rows if r["var"] == var and r["model"] == m and r["op"] == op]
                t, d, b = (ms([r[q] for r in sel]) for q in ("t", "kl", "beta"))
                md.append(f"| {var} | {label} | {op} | {t[0]:.3f} ± {t[1]:.3f} | {d[0]:.2e} ± {d[1]:.1e} | "
                          f"{b[0]:.1f} ± {b[1]:.1f} | {sum(r['degenerate'] for r in sel)}/{len(sel)} |")
    (folder / "gi_same_pd_summary.md").write_text("\n".join(md) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folders", nargs="+", type=Path)
    ap.add_argument("--n-min", type=int, default=30)
    ap.add_argument("--kl-order", default="qp", choices=["qp", "pq"])
    a = ap.parse_args()
    for folder in a.folders:
        analyze(folder, a.n_min, a.kl_order)
        print(f"== {folder}\n{(folder / 'table_same_pd.md').read_text()}")


if __name__ == "__main__":
    main()
