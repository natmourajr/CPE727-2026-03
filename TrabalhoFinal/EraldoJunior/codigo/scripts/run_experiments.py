#!/usr/bin/env python
"""Roda a tabela do trabalho final e a análise de GI.

Exemplo:
  python scripts/run_experiments.py --sig 'data/zee/mu0/*.NTUPLE.root' --bkg 'data/jets/mu0/*.NTUPLE.root' \
      --out results/mu0 --models baseline deep deep_reg ae --folds 5 --inits 3

Teste independente, como no Micael (treino com <mu> ≈ 250, teste com <mu> ≈ 300; tese p. 88):
  python scripts/run_experiments.py --sig 'data/zee/mu250/*' --bkg 'data/jets/mu250/*' \
      --test-sig 'data/zee/mu300/*' --test-bkg 'data/jets/mu300/*' --out results/mu250_300
Sem --test-sig/--test-bkg, o teste é 1/5 dos eventos de --sig/--bkg, separado por evento.

Saídas em --out:
  table.md / table.csv   P_D, P_F, SP por ponto de operação (média ± desvio entre folds), validação e teste
  gi.csv                 t, D_KL residual e β de cada modelo/ponto de operação/variável, por fold
  gi_summary.md          média ± desvio de t, D_KL e β entre folds
  scores.npz             scores de teste por modelo e fold (para refazer figuras sem retreinar)
Com --mlflow, a rodada também é registrada no MLflow (ver scripts/log_mlflow.py).
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np

from tfdl import data, gi, metrics, train

LABELS = {"baseline": "Baseline (MLP 5, Micael)", "deep": "DeepNN", "deep_reg": "DeepNN + Regul.",
          "ae": "AutoEncoder + Classificador", "ae32": "AE (resumo 32, congelado)",
          "ae_ft": "AE (resumo 8, ajuste fino)", "ae32_ft": "AE (resumo 32, ajuste fino)"}


def fmt(m, s, pct=True):
    k = 100 if pct else 1
    return f"{m * k:.2f} ± {s * k:.2f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sig", nargs="+", required=True)
    ap.add_argument("--bkg", nargs="+", required=True)
    ap.add_argument("--test-sig", nargs="+", help="teste independente: sinal (requer --test-bkg)")
    ap.add_argument("--test-bkg", nargs="+", help="teste independente: fundo (requer --test-sig)")
    ap.add_argument("--rings", default="std", choices=list(data.RINGS_BRANCHES),
                    help="std = anéis sem corte sigma (cl_rings_Rings); l0 = com corte 2σ (cl_ringsL0)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--models", nargs="+", default=["baseline", "deep", "deep_reg", "ae"])
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--inits", type=int, default=3)
    ap.add_argument("--max-epochs", type=int, default=300)
    ap.add_argument("--patience", type=int, default=25)
    ap.add_argument("--et-min", type=float, default=15.0)
    ap.add_argument("--n-min", type=int, default=30, help="contagem mínima por bin na GI (tese: 30)")
    ap.add_argument("--kl-order", default="qp", choices=["qp", "pq"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mlflow", action="store_true", help="registra a rodada no MLflow (src/tfdl/tracking.py)")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    if bool(a.test_sig) != bool(a.test_bkg):
        ap.error("--test-sig e --test-bkg vão juntos")
    ds = data.select(data.load_signal_background(a.sig, a.bkg, rings=a.rings), et_min=a.et_min)
    print(f"clusters: {len(ds)}  sinal: {(ds.label == 1).sum()}  fundo: {(ds.label == 0).sum()}  "
          f"<mu>={ds.avgmu.mean():.1f}")
    if a.test_sig:
        te_ds = data.select(data.load_signal_background(a.test_sig, a.test_bkg, rings=a.rings), et_min=a.et_min)
        te_ds.group = te_ds.group + (np.int64(1) << 52)   # ids de evento distintos dos de treino
        print(f"teste independente: {len(te_ds)}  sinal: {(te_ds.label == 1).sum()}  "
              f"fundo: {(te_ds.label == 0).sum()}  <mu>={te_ds.avgmu.mean():.1f}")
        n_dev = len(ds)
        ds = data.Dataset.concat([ds, te_ds])
        split = (np.arange(n_dev), np.arange(n_dev, len(ds)))
    X, y, g = data.normalize_rings(ds.rings), ds.label, ds.group
    if not a.test_sig:
        split = train.split_test(y, g, seed=a.seed)
    (out / "config.json").write_text(json.dumps({**vars(a), "n_sig": int((y == 1).sum()),
                                                 "n_bkg": int((y == 0).sum()),
                                                 "n_test": int(len(split[1])),
                                                 "mu_dev": float(ds.avgmu[split[0]].mean()),
                                                 "mu_test": float(ds.avgmu[split[1]].mean())}, indent=2))
    results = {}
    for name in a.models:
        t0 = time.time()
        results[name] = train.run_kfold(X, y, g, name, n_folds=a.folds, n_inits=a.inits, seed=a.seed,
                                        test_split=split, max_epochs=a.max_epochs, patience=a.patience,
                                        verbose=True)
        print(f"[{name}] {time.time() - t0:.0f} s")

    # ---- tabela de figuras de mérito
    rows = []
    for name, res in results.items():
        for split_name in ("val", "test"):
            s = train.summarize(res, split_name)
            rows.append({"model": name, "split": split_name, **{k: f"{v[0]:.5f}±{v[1]:.5f}" for k, v in s.items()}})
    with open(out / "table.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
    md = ["| Modelo | Conjunto | SP máx | Tight P_D / P_F | Medium P_D / P_F | Loose P_D / P_F |",
          "|---|---|---|---|---|---|"]
    for name, res in results.items():
        for split_name in ("val", "test"):
            s = train.summarize(res, split_name)
            cells = [f"{fmt(*s[op + '_pd'])} / {fmt(*s[op + '_pf'])}" for op in metrics.OPERATING_POINTS]
            md.append(f"| {LABELS[name]} | {split_name} | {fmt(*s['sp_max'])} | " + " | ".join(cells) + " |")
    (out / "table.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))

    # ---- geometria da informação: cada modelo contra a curva Tight→Loose do baseline, fold a fold
    te = split[1]
    gi_rows = []
    for var in data.SHOWER_SHAPES:
        for k in range(a.folds):
            ref = results["baseline"]["folds"][k]
            cand = {n: (r["folds"][k]["test_score"], r["folds"][k]["thresholds"]) for n, r in results.items()}
            try:
                rows_k = gi.distortion_study(ref["test_score"], ref["thresholds"], cand, ds.ss[var][te], y[te],
                                             n_min=a.n_min, kl_order=a.kl_order)
            except ValueError as e:
                print(f"GI {var} fold {k}: {e}")
                continue
            gi_rows += [{"var": var, "fold": k, **r} for r in rows_k]
    if gi_rows:
        with open(out / "gi.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=gi_rows[0].keys()); w.writeheader(); w.writerows(gi_rows)
        md = ["| Variável | Modelo | Ponto | t | D_KL residual | β (°) | folds degenerados |",
              "|---|---|---|---|---|---|---|"]

        def ms(vals):
            v = np.array(vals, float); v = v[np.isfinite(v)]
            if not len(v):
                return np.nan, np.nan
            return v.mean(), (v.std(ddof=1) if len(v) > 1 else 0.0)

        for var in data.SHOWER_SHAPES:
            for name in results:
                for op in metrics.OPERATING_POINTS:
                    sel = [r for r in gi_rows if r["var"] == var and r["model"] == name and r["op"] == op]
                    if not sel:
                        continue
                    st = {m: ms([r[m] for r in sel]) for m in ("t", "kl", "beta")}
                    ndeg = sum(r["degenerate"] for r in sel)
                    md.append(f"| {var} | {LABELS[name]} | {op} | {st['t'][0]:.3f} ± {st['t'][1]:.3f} | "
                              f"{st['kl'][0]:.2e} ± {st['kl'][1]:.1e} | {st['beta'][0]:.1f} ± {st['beta'][1]:.1f} | "
                              f"{ndeg}/{len(sel)} |")
        (out / "gi_summary.md").write_text("\n".join(md) + "\n")
        print("\n".join(md))

    np.savez_compressed(out / "scores.npz", test_idx=te, y_test=y[te],
                        **{f"{n}_fold{f['fold']}": f["test_score"] for n, r in results.items() for f in r["folds"]},
                        **{f"ss_{v}": ds.ss[v][te] for v in data.SHOWER_SHAPES},
                        et_test=ds.et[te], eta_test=ds.eta[te])
    if a.mlflow:
        from tfdl import tracking
        tracking.log_result_dir(out)


if __name__ == "__main__":
    main()
