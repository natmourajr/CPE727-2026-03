#!/usr/bin/env python
"""Teste da hipótese do BatchNorm: AdaBN no cenário treino µ = 0 → teste µ = 300.

O DeepNN + Regul. é treinado em µ = 0 (blocos 0–7), como em x3_mu0_para_mu300. Depois, sem mexer
em nenhum peso, as médias e variâncias das camadas de BatchNorm são reestimadas com dados SEM rótulo
de outro domínio (AdaBN, Li et al., 2016) e o teste em µ = 300 é refeito:

  original       estatísticas de µ = 0 (o que foi feito em x3)
  adabn_mu250    estatísticas reestimadas nos clusters de µ = 250 (não toca no teste)
  adabn_mu300    estatísticas reestimadas nos próprios clusters de teste de µ = 300, sem rótulo
                 (variante transdutiva, limite superior do que a AdaBN pode recuperar)

Se a queda vier das estatísticas do BatchNorm, o SP deve voltar para perto do obtido treinando em
µ = 250 (86,94 sem corte; 87,95 com corte).

  python scripts/adabn_test.py --rings std --out results/adabn_std
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from tfdl import data, metrics, train
from tfdl.models import predict


def files(pattern):
    return sorted(glob.glob(pattern))


def load_xy(sig, bkg, rings, et_min):
    ds = data.select(data.load_signal_background(sig, bkg, rings=rings), et_min=et_min)
    return ds, data.normalize_rings(ds.rings), ds.label


def adabn(model, X_target, batch=1024):
    """Cópia do modelo com as estatísticas de BatchNorm reestimadas em X_target (sem rótulos)."""
    import copy
    m = copy.deepcopy(model)
    bns = [mod for mod in m.modules() if isinstance(mod, nn.BatchNorm1d)]
    m.eval()                                   # dropout desligado
    for bn in bns:
        bn.reset_running_stats()
        bn.momentum = None                     # média cumulativa sobre todos os lotes
        bn.train()                             # só o BN acumula estatísticas
    Xt = torch.as_tensor(X_target)
    with torch.no_grad():
        for i in range(0, len(Xt), batch):
            m(Xt[i:i + batch])
    m.eval()
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rings", default="std", choices=list(data.RINGS_BRANCHES))
    ap.add_argument("--out", required=True)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--inits", type=int, default=3)
    ap.add_argument("--et-min", type=float, default=15.0)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    tr_ds, Xtr, ytr = load_xy(files("data/zee/mu0/zee_000[0-7].NTUPLE.root"),
                              files("data/jets/mu0/jets_000[0-7].NTUPLE.root"), a.rings, a.et_min)
    te_ds, Xte, yte = load_xy(files("data/zee/mu300/*.NTUPLE.root"),
                              files("data/jets/mu300/*.NTUPLE.root"), a.rings, a.et_min)
    _, X250, _ = load_xy(files("data/zee/mu250/*.NTUPLE.root"),
                         files("data/jets/mu250/*.NTUPLE.root"), a.rings, a.et_min)
    print(f"treino µ=0: {len(ytr)}  teste µ=300: {len(yte)}  µ=250 (sem rótulo): {len(X250)}")

    X = np.concatenate([Xtr, Xte]); y = np.concatenate([ytr, yte])
    g = np.concatenate([tr_ds.group, te_ds.group + (np.int64(1) << 52)])
    split = (np.arange(len(ytr)), np.arange(len(ytr), len(y)))
    res = train.run_kfold(X, y, g, "deep_reg", n_folds=a.folds, n_inits=a.inits, seed=a.seed,
                          test_split=split, verbose=True)

    rows = []
    for f in res["folds"]:
        variants = {"original": f["model"], "adabn_mu250": adabn(f["model"], X250),
                    "adabn_mu300": adabn(f["model"], Xte)}
        for name, m in variants.items():
            s = predict(m, Xte)
            tab, _ = metrics.operating_point_table(s, yte, f["thresholds"])
            rows.append({"fold": f["fold"], "variant": name, "sp_max": metrics.max_sp(s, yte),
                         "tight_pd": tab["tight"]["pd"], "tight_pf": tab["tight"]["pf"]})
    (out / "adabn.json").write_text(json.dumps({"config": vars(a), "rows": rows}, indent=2))

    md = ["| Variante | SP máx (%) | P_D Tight (%) | P_F Tight (%) |", "|---|---|---|---|"]
    for name in ("original", "adabn_mu250", "adabn_mu300"):
        sel = [r for r in rows if r["variant"] == name]
        cell = lambda k: f"{100 * np.mean([r[k] for r in sel]):.2f} ± {100 * np.std([r[k] for r in sel], ddof=1):.2f}"
        md.append(f"| {name} | {cell('sp_max')} | {cell('tight_pd')} | {cell('tight_pf')} |")
    (out / "adabn.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
