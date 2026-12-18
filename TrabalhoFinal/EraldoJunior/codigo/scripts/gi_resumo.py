#!/usr/bin/env python
"""Resume a saída de scripts/gi_todos.py.

Para cada condição, variável, modelo e ponto de operação:
  * média ± desvio entre os 15 folds de t, resíduo (kl), t − nulo (dt) e resíduo − nulo (dkl), nos dois modos;
  * IC 95 % (percentis) do bootstrap por evento da média entre folds (só modo "mesmo_pd");
  * fração de folds com t na borda (t = 0 ou t = 1).

Uso:
  python scripts/gi_resumo.py --dir results/revisao/gi_todos
Escreve resumo.csv e resumo.md na mesma pasta.
"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

CONDS = ("mu0", "mu0_l0", "mu250_300", "mu250_300_l0")
COND_LABEL = {"mu0": "µ = 0", "mu0_l0": "µ = 0, sem cortes L0", "mu250_300": "250 → 300",
              "mu250_300_l0": "250 → 300, sem cortes L0"}
MODELS = ("baseline_tese", "nulo", "deep_reg_tese", "deep_reg_ajustada", "hgb", "logreg")
LABEL = {"baseline_tese": "Baseline (tese)", "nulo": "nulo (Baseline tese, outro fold)",
         "deep_reg_tese": "DeepNN + Regul. (tese)", "deep_reg_ajustada": "DeepNN + Regul. (ajustada)",
         "hgb": "Gradient boosting", "logreg": "Regressão logística"}
VARS = ("reta", "rhad", "eratio")
OPS = ("tight", "medium", "loose")
QS = ("t", "kl", "dt", "dkl")


def read(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=Path, default=Path("results/revisao/gi_todos"))
    a = ap.parse_args()
    out_rows = []
    for cond in CONDS:
        pt, bt = a.dir / f"gi_{cond}.csv", a.dir / f"boot_{cond}.csv"
        if not pt.exists():
            continue
        rows = read(pt)
        nul = {(r["mode"], r["var"], r["fold"], r["op"]): (float(r["t"]), float(r["kl"]))
               for r in rows if r["model"] == "nulo"}
        acc = defaultdict(lambda: defaultdict(list))
        for r in rows:
            k = (r["mode"], r["var"], r["model"], r["op"])
            t, kl = float(r["t"]), float(r["kl"])
            tn, kn = nul[(r["mode"], r["var"], r["fold"], r["op"])]
            acc[k]["t"].append(t)
            acc[k]["kl"].append(kl)
            acc[k]["dt"].append(t - tn)
            acc[k]["dkl"].append(kl - kn)
            acc[k]["borda"].append(t <= 1e-9 or t >= 1 - 1e-9)
        boot = defaultdict(lambda: defaultdict(list))
        if bt.exists():
            for r in read(bt):
                k = ("mesmo_pd", r["var"], r["model"], r["op"])
                for q in QS:
                    boot[k][q].append(float(r[q]))
        for k, v in acc.items():
            row = {"cond": cond, "mode": k[0], "var": k[1], "model": k[2], "op": k[3], "n_folds": len(v["t"]),
                   "frac_borda": float(np.mean(v["borda"]))}
            for q in QS:
                x = np.array(v[q])
                row[f"{q}_mean"] = float(np.mean(x))
                row[f"{q}_sd"] = float(np.std(x, ddof=1))
                b = np.array(boot[k][q]) if k in boot else np.array([])
                row[f"{q}_lo"], row[f"{q}_hi"] = ((float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5)))
                                                  if b.size else (np.nan, np.nan))
                row[f"{q}_B"] = int(b.size)
            out_rows.append(row)
    with open(a.dir / "resumo.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=out_rows[0].keys())
        w.writeheader()
        w.writerows(out_rows)

    idx = {(r["cond"], r["mode"], r["var"], r["model"], r["op"]): r for r in out_rows}

    def ci(r, q, fmt):
        s = f"{fmt.format(r[q + '_mean'])} ± {fmt.replace('+', '').format(r[q + '_sd'])}"
        if not np.isnan(r[q + "_lo"]):
            s += f" [{fmt.format(r[q + '_lo'])}; {fmt.format(r[q + '_hi'])}]"
        return s

    md = ["# Geometria da informação em todos os modelos: resumo", "",
          "Gerado por `scripts/gi_resumo.py` a partir de `scripts/gi_todos.py`. Estrada = Baseline (tese) em cada fold.",
          "Cada célula: média ± desvio entre os 15 folds [IC 95 % do bootstrap por evento da média entre folds].",
          "t = posição na estrada (0 = Tight do Baseline, 1 = Loose); dt = t − t do nulo; "
          "resíduo = D_KL(q ‖ p_t) × 10³; dres = resíduo − resíduo do nulo (× 10³).", ""]
    for mode in ("mesmo_pd", "validacao"):
        md += [f"## Modo {mode}", ""]
        for cond in CONDS:
            if not any(k[0] == cond for k in idx):
                continue
            for var in VARS:
                md += [f"### {COND_LABEL[cond]}, {var}", "",
                       "| ponto | modelo | t | dt | resíduo ×10³ | dres ×10³ | borda |", "|---|---|---|---|---|---|---|"]
                for op in OPS:
                    for m in MODELS:
                        r = idx.get((cond, mode, var, m, op))
                        if r is None:
                            continue
                        r3 = {**r}
                        for q in ("kl", "dkl"):
                            for s in ("_mean", "_sd", "_lo", "_hi"):
                                r3[q + s] = r[q + s] * 1e3
                        md.append(f"| {op} | {LABEL[m]} | {ci(r, 't', '{:.2f}')} | {ci(r, 'dt', '{:+.2f}')} | "
                                  f"{ci(r3, 'kl', '{:.2f}')} | {ci(r3, 'dkl', '{:+.2f}')} | "
                                  f"{r['frac_borda']:.0%} |")
                md.append("")
    (a.dir / "resumo.md").write_text("\n".join(md) + "\n")
    print(f"{len(out_rows)} linhas -> {a.dir / 'resumo.csv'}, {a.dir / 'resumo.md'}")


if __name__ == "__main__":
    main()
