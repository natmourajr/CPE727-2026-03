#!/usr/bin/env python
"""Geometria da informação para os modelos que sustentam as conclusões.

Pergunta: quais elétrons cada modelo aceita, comparado ao Baseline treinado como na tese?

Desenho:
  * referência (a "estrada"): Baseline com o protocolo da tese, fold a fold; p_Tight e p_Loose são as pdfs de cada
    shower shape entre os elétrons que ele aprova nesses pontos;
  * candidatos: DeepNN + Regul. (tese), DeepNN + Regul. (ajustada, grid rodada 2), gradient boosting e regressão
    logística, todos com os mesmos 3 × 5 folds e o mesmo teste;
  * ordem da divergência: D_KL(q ‖ p_t) (gi.project, kl_order="qp"): t = onde q cai na estrada, resíduo = quanto
    fica fora dela; β = 90° no interior por construção, então não é usado como medida;
  * limiares: "mesmo_pd" (principal) recalibra cada modelo/fold no próprio teste para P_D = 90/95/99 %
    (diagnóstico, como analyze_same_pd.py; necessário em 300, onde os limiares de 250 dão P_D diferentes);
    "validacao" usa os limiares da validação guardados em final.json (complemento);
  * nível nulo: o Baseline da tese do fold k+1 projetado na estrada do fold k (quanto um modelo idêntico, só
    retreinado, "sai da estrada");
  * incerteza: desvio entre os 15 folds e bootstrap por evento do teste (B reamostragens; em "mesmo_pd" os
    limiares são recalibrados em cada reamostragem) da média entre folds, para t, resíduo, t − nulo e
    resíduo − nulo. O nulo importa também para t: como t ≥ 0, o ruído de retreino já o empurra para cima.

Não treina nada: lê os scores.npz das rodadas (results/revisao/protocolo_tese, results/grid_r2,
results/auditoria, results/eda). Os cortes em R_η/R_had/E_ratio ficam fora: cortam a própria variável medida.

Uso:
  python scripts/gi_todos.py --out results/revisao/gi_todos --B 200
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from tfdl import data, gi, metrics, stats  # noqa: E402
import paired_test  # noqa: E402

CONDS = ("mu0", "mu0_l0", "mu250_300", "mu250_300_l0")
N_FOLDS = 15
# nome -> (pasta de resultados, prefixo no scores.npz, rótulo)
MODELS = {
    "baseline_tese": ("results/revisao/protocolo_tese", "baseline", "Baseline (tese)"),
    "deep_reg_tese": ("results/revisao/protocolo_tese", "deep_reg", "DeepNN + Regul. (tese)"),
    "deep_reg_ajustada": ("results/grid_r2", "deep_reg", "DeepNN + Regul. (ajustada)"),
    "hgb": ("results/auditoria", "hgb", "Gradient boosting"),
    "logreg": ("results/eda", "logreg", "Regressão logística"),
}
NULL = "nulo"
OPS = tuple(metrics.OPERATING_POINTS)


def load(cond):
    z, thr = {}, {}
    for name, (folder, key, _) in MODELS.items():
        f = ROOT / folder / cond
        npz = np.load(f / "scores.npz")
        z[name] = [npz[f"{key}_fold{k}"] for k in range(N_FOLDS)]
        fin = json.loads((f / "final.json").read_text())[key]
        thr[name] = [fin[k]["thresholds"] for k in range(N_FOLDS)]
    ref = np.load(ROOT / MODELS["baseline_tese"][0] / cond / "scores.npz")
    for name in MODELS:  # mesmo teste em todas as rodadas
        other = np.load(ROOT / MODELS[name][0] / cond / "scores.npz")
        assert np.array_equal(other["test_idx"], ref["test_idx"]), name
    y = ref["y_test"]
    ss = {v: ref[f"ss_{v}"] for v in data.SHOWER_SHAPES}
    cfg = json.loads((ROOT / MODELS["baseline_tese"][0] / cond / "config.json").read_text())
    groups, y_check, _ = paired_test.test_groups(cfg)
    assert np.array_equal(y_check, y), "rótulos do teste não batem"
    ev = stats.event_index(groups)
    return z, thr, y, ss, ev


def study(z, thr, y, ss, idx, mode, n_min):
    """Uma passada completa (todas as variáveis e folds) no subconjunto idx do teste."""
    yy = y[idx]
    out = []
    for k in range(N_FOLDS):
        cand = {}
        for name in MODELS:
            s = z[name][k][idx]
            t = thr[name][k] if mode == "validacao" else metrics.operating_point_table(s, yy)[1]
            cand[name] = (s, t)
        kn = (k + 1) % N_FOLDS
        s = z["baseline_tese"][kn][idx]
        cand[NULL] = (s, thr["baseline_tese"][kn] if mode == "validacao" else metrics.operating_point_table(s, yy)[1])
        for var in data.SHOWER_SHAPES:
            try:
                rows = gi.distortion_study(*cand["baseline_tese"], cand, ss[var][idx], yy, n_min=n_min, kl_order="qp")
            except ValueError:
                continue
            out += [{"var": var, "fold": k, **r} for r in rows]
    return out


def fold_means(rows):
    """Média entre folds de t, kl, (t − t do nulo) e (kl − kl do nulo) por (var, modelo, ponto)."""
    acc = {}
    nul = {(r["var"], r["fold"], r["op"]): (r["t"], r["kl"]) for r in rows if r["model"] == NULL}
    for r in rows:
        key = (r["var"], r["model"], r["op"])
        a = acc.setdefault(key, {"t": [], "kl": [], "dt": [], "dkl": []})
        tn, kn = nul.get((r["var"], r["fold"], r["op"]), (np.nan, np.nan))
        a["t"].append(r["t"])
        a["kl"].append(r["kl"])
        a["dt"].append(r["t"] - tn)
        a["dkl"].append(r["kl"] - kn)
    return {k: {q: float(np.nanmean(v)) for q, v in a.items()} for k, a in acc.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "results/revisao/gi_todos")
    ap.add_argument("--conds", nargs="+", default=list(CONDS))
    ap.add_argument("--B", type=int, default=200)
    ap.add_argument("--n-min", type=int, default=30)
    ap.add_argument("--seed", type=int, default=12345)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    # sem "conds": as condições rodam em processos paralelos (um por condição) e cada uma grava o seu timing_*.json
    cfg = {k: v for k, v in vars(a).items() if k != "conds"}
    (a.out / "config.json").write_text(json.dumps({**cfg, "out": str(a.out), "models": MODELS}, indent=2,
                                                  ensure_ascii=False))
    for cond in a.conds:
        t0 = time.time()
        z, thr, y, ss, ev = load(cond)
        n = len(y)
        allidx = np.arange(n)
        point = []
        for mode in ("mesmo_pd", "validacao"):
            point += [{"cond": cond, "mode": mode, **r} for r in study(z, thr, y, ss, allidx, mode, a.n_min)]
        with open(a.out / f"gi_{cond}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=point[0].keys())
            w.writeheader()
            w.writerows(point)
        # bootstrap por evento, só no modo principal
        rng = np.random.default_rng(a.seed)
        n_ev = ev.max() + 1
        members = [np.flatnonzero(ev == e) for e in range(n_ev)]
        boot = []
        for b in range(a.B):
            pick = rng.integers(0, n_ev, n_ev)
            idx = np.concatenate([members[e] for e in pick])
            fm = fold_means(study(z, thr, y, ss, idx, "mesmo_pd", a.n_min))
            boot += [{"cond": cond, "b": b, "var": k[0], "model": k[1], "op": k[2], **v} for k, v in fm.items()]
            if (b + 1) % 20 == 0:
                print(f"{cond}: bootstrap {b + 1}/{a.B} ({time.time() - t0:.0f} s)", flush=True)
        with open(a.out / f"boot_{cond}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=boot[0].keys())
            w.writeheader()
            w.writerows(boot)
        (a.out / f"timing_{cond}.json").write_text(json.dumps({"cond": cond, "segundos": time.time() - t0, "n_test": n,
                                                               "n_eventos": int(n_ev), "B": a.B}))
        print(f"== {cond}: {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
