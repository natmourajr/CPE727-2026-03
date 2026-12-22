#!/usr/bin/env python
"""Grid search dos hiperparâmetros, só na validação. Lógica em src/tfdl/grid.py.

Uma condição (fase 1 = grade nos folds de desenvolvimento; escolha; fase 2 = retreino e teste):
  python scripts/grid_search.py --config configs/grid/mu0.toml --out results/grid/mu0 --workers 36

Teste rápido (subconjunto de eventos, 2 folds, 20 épocas, 2 combinações por modelo):
  python scripts/grid_search.py --config configs/grid/mu0.toml --out results/grid/quick_mu0 \
      --subsample 0.2 --folds 2 --max-epochs 20 --inits 1 --limit-combos 2 --workers 8

Medida de tempo por época (todos os dados, todas as combinações, só o fold 0, sem fase 2):
  python scripts/grid_search.py --config configs/grid/mu0.toml --out results/grid/probe_mu0 \
      --only-folds 0 --max-epochs 20 --phase 1 --workers 36

Saídas em --out:
  phase1_runs.jsonl   um treino por linha (fold, SP de validação, épocas, tempo); permite retomar
  grid.csv / grid.md  uma linha por combinação: parâmetros, SP val média ± desvio, épocas, tempo
  best.json           por modelo: escolha da regra do um erro-padrão e de maior média, com os empates
  table.md/.csv, config.json, scores.npz   fase 2, no formato de run_experiments.py: <modelo> = escolha da
                      regra; <modelo>_top = escolha de maior média (só quando difere)
  final.json          detalhes da fase 2 por fold (inicialização escolhida, épocas, limiares)
  timing.json         ambiente (máquina, processos, versões) e tempo de cada fase

Análise (na maquina3, com as quatro condições e as rodadas originais em results/<condição>):
  python scripts/grid_search.py --analyze --grid-root results/grid --fixed-root results \
      --out results/grid/analysis
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np


# ============================================================================================ análise
CONDITIONS = {"mu0": "µ = 0, sem corte", "mu0_l0": "µ = 0, 2σ",
              "mu250_300": "µ = 250 → 300, sem corte", "mu250_300_l0": "µ = 250 → 300, 2σ"}
MODELS = ["baseline", "deep", "deep_reg", "ae"]
SHORT = {"baseline": "Baseline", "deep": "DeepNN", "deep_reg": "DeepNN + Regul.", "ae": "AE + Classif.",
         "baseline_bn": "Baseline + BatchNorm"}
CUT_PAIRS = {"µ = 0": ("mu0", "mu0_l0"), "µ = 250 → 300": ("mu250_300", "mu250_300_l0")}
# paleta categórica validada de scripts/make_figures.py (mesma ordem): regra 1 EP, atual, maior média
SERIES = ["#2a78d6", "#eb6834", "#1baf7a"]
SURFACE, TEXT, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"


def _paired_module():
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import paired_test                      # weighted_max_sp, holm, test_groups
    return paired_test


def _test_rows(table_csv):
    import csv
    rows = {r["model"]: r for r in csv.DictReader(open(table_csv)) if r["split"] == "test"}
    return {m: {k: tuple(float(x) for x in v.split("±")) for k, v in r.items() if "±" in v} for m, r in rows.items()}


def paired_rows(scores, y, ev, comparisons, folds, boot, rng):
    """Mesma conta de scripts/paired_test.py: t pareado, Nadeau–Bengio e bootstrap por evento, com Holm.

    scores: {rótulo: [nota de teste do fold k]}; comparisons: [(A, B)] com rótulos de scores.
    """
    from scipy import stats
    pt = _paired_module()
    rho = 1 / folds / (1 - 1 / folds)
    labels = sorted({x for c in comparisons for x in c})
    orders = {m: [np.argsort(-scores[m][k]) for k in range(folds)] for m in labels}
    ones, n_ev = np.ones(len(y)), ev.max() + 1
    sp = {m: np.array([pt.weighted_max_sp(orders[m][k], y, ones) for k in range(folds)]) for m in labels}
    bs = {c: np.empty(boot) for c in comparisons}
    for b in range(boot):
        w = np.bincount(rng.integers(0, n_ev, n_ev), minlength=n_ev)[ev].astype(float)
        spb = {m: np.mean([pt.weighted_max_sp(orders[m][k], y, w) for k in range(folds)]) for m in labels}
        for (A, B) in comparisons:
            bs[(A, B)][b] = spb[A] - spb[B]
    rows = []
    for (A, B) in comparisons:
        d = sp[A] - sp[B]
        _, p_t = stats.ttest_rel(sp[A], sp[B]) if np.any(d != 0) else (0.0, 1.0)
        se = np.sqrt((1 / folds + rho) * d.var(ddof=1))
        p_nb = 2 * stats.t.sf(abs(d.mean()) / se, folds - 1) if se > 0 else 1.0
        p_boot = max(min(1.0, 2 * min((bs[(A, B)] <= 0).mean(), (bs[(A, B)] >= 0).mean())), 1 / boot)
        rows.append({"A": A, "B": B, "delta_mean": d.mean(), "delta_sd": d.std(ddof=1), "folds_pos": int((d > 0).sum()),
                     "p_t": p_t, "p_nb": p_nb, "ci_lo": np.percentile(bs[(A, B)], 2.5),
                     "ci_hi": np.percentile(bs[(A, B)], 97.5), "p_boot": p_boot, "n_events": int(n_ev)})
    for key in ("p_t", "p_nb", "p_boot"):
        for r, adj in zip(rows, pt.holm([r[key] for r in rows])):
            r[key + "_holm"] = adj
    return rows


def _short_combo(combo, model):
    """Rótulo curto para a figura: tira as chaves constantes (hidden do baseline, batchnorm, freeze)."""
    drop = {"batchnorm", "freeze"} | ({"hidden"} if model == "baseline" else set())
    ren = {"hidden": "", "weight_decay": "L2=", "dropout": "drop=", "encoder": "enc ", "latent": "lat=",
           "head": "clf ", "batch": "lote=", "lr": "lr="}
    parts = []
    for kv in combo.split(" "):
        k, v = kv.split("=", 1)
        if k not in drop:
            parts.append(f"{ren.get(k, k + '=')}{v}")
    return "  ".join(parts)


def figure(cond, rows, best, out_png, models=None, top_n=None, title=None):
    """Uma faixa por modelo. top_n: só as top_n combinações de maior média (+ as escolhidas e a atual)."""
    models = models or MODELS
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from tfdl import plotfmt
    plotfmt.install()                                # símbolos em mathtext (P_D, R_had, D_KL…)
    plt.rcParams.update({"figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
                         "font.size": 11, "text.color": TEXT, "axes.labelcolor": MUTED, "xtick.color": MUTED,
                         "ytick.color": TEXT, "axes.edgecolor": GRID, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.spines.left": False, "axes.grid": True,
                         "axes.grid.axis": "x", "grid.color": GRID, "axes.axisbelow": True})
    per = {}
    for m in models:
        rs = sorted([r for r in rows if r["model"] == m], key=lambda r: r["sp_val_mean"])
        if top_n:
            b = best["models"][m]
            keep = {r["combo"] for r in rs[-top_n:]} | {b["combo"], b["top_combo"]}
            rs = [r for r in rs if r["combo"] in keep or r["is_fixed"]]
        per[m] = rs
    n_rows = sum(len(v) for v in per.values())
    fig, axes = plt.subplots(len(models), 1, figsize=(9.5, 1.2 + 0.22 * n_rows + 0.6 * len(models)),
                             gridspec_kw={"height_ratios": [len(per[m]) + 2 for m in models]})
    for ax, m in zip(axes, models):
        rs, b = per[m], best["models"][m]
        yy = np.arange(len(rs))
        ax.axvspan(100 * b["threshold"], 100 * b["top_sp_val"], color=GRID, alpha=0.6, lw=0, zorder=0)
        for y, r in zip(yy, rs):
            # papéis do ponto, em ordem de prioridade: regra 1 EP (azul), maior média (verde), atual (laranja)
            roles = [c for c, ok in ((SERIES[0], r["combo"] == b["combo"]), (SERIES[2], r["combo"] == b["top_combo"]),
                                     (SERIES[1], r["is_fixed"])) if ok]
            color = roles[0] if roles else MUTED
            mu, sd = 100 * r["sp_val_mean"], 100 * r["sp_val_sd"]
            ax.errorbar([mu], [y], xerr=[sd], fmt="none", ecolor=color, elinewidth=2, zorder=2)
            ax.plot([mu], [y], "o", ms=8 if roles else 6, color=color, mec=SURFACE, mew=2, zorder=3)
            for j, ring in enumerate(roles[1:]):      # papéis adicionais: anéis em volta do ponto
                ax.plot([mu], [y], "o", ms=13 + 5 * j, mfc="none", mec=ring, mew=2, zorder=4)
        ax.set_yticks(yy, [f"{_short_combo(r['combo'], m)}  ({r['n_params']:,} par.)".replace(",", ".") for r in rs],
                      fontsize=8.5)
        ax.set_ylim(-0.8, len(rs) - 0.2)
        n_all = sum(r["model"] == m for r in rows)
        ax.set_title(SHORT.get(m, m) + (f"  (top {len(rs)} de {n_all})" if len(rs) < n_all else ""), loc="left",
                     fontsize=12, color=TEXT)
    axes[-1].set_xlabel(f"SP máximo de validação (%), média ± desvio-padrão entre {rows[0]['n_folds']} folds")
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    handles = [Line2D([], [], marker="o", ls="", color=SERIES[0], ms=8, label="regra 1 EP"),
               Line2D([], [], marker="o", ls="", color=SERIES[2], ms=8, label="maior média"),
               Line2D([], [], marker="o", ls="", color=SERIES[1], ms=8, label="atual (fixa)"),
               Line2D([], [], marker="o", ls="", color=MUTED, ms=6, label="outras"),
               Patch(color=GRID, label="empate: melhor − 1 EP")]
    top = 1 - 0.75 / fig.get_figheight()               # título e legenda em faixas próprias, sem sobreposição
    fig.suptitle(title or f"Grid search — {CONDITIONS[cond]}", x=0.01, y=0.995, ha="left", va="top", fontsize=13)
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.01, 1 - 0.35 / fig.get_figheight()), ncol=5,
               frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, top))
    fig.savefig(out_png, dpi=130)
    plt.close(fig)


def analyze(grid_root, fixed_root, out, boot=2000, seed=12345):
    import csv
    out.mkdir(parents=True, exist_ok=True)
    pt = _paired_module()
    rng = np.random.default_rng(seed)
    md = ["# Grid search: configuração fixa × escolhidas (teste)", "",
          "SP máximo e P_D / P_F no teste, média ± desvio entre os 5 folds (%). Fixa = rodada original "
          f"(`{fixed_root}/<condição>`); regra 1 EP e maior média = fase 2 do grid search (`{grid_root}/<condição>`). "
          "A linha \"maior média\" só aparece quando difere da regra.", ""]
    comp_rows, data = [], {}
    for cond, clabel in CONDITIONS.items():
        gdir, fdir = grid_root / cond, fixed_root / cond
        best = json.loads((gdir / "best.json").read_text())
        rows = [{**r, "sp_val_mean": float(r["sp_val_mean"]), "sp_val_sd": float(r["sp_val_sd"]),
                 "n_params": int(r["n_params"]), "n_folds": int(r["n_folds"]), "is_fixed": r["is_fixed"] == "True"}
                for r in csv.DictReader(open(gdir / "grid.csv"))]
        figure(cond, rows, best, out / f"fig_grid_{cond}.png")
        tg, tf = _test_rows(gdir / "table.csv"), _test_rows(fdir / "table.csv")
        zg, zf = np.load(gdir / "scores.npz"), np.load(fdir / "scores.npz")
        assert np.array_equal(zg["test_idx"], zf["test_idx"]) and np.array_equal(zg["y_test"], zf["y_test"]), cond
        cfg = json.loads((fdir / "config.json").read_text())
        groups, y_check, _ = pt.test_groups(cfg)
        y = zg["y_test"]
        assert np.array_equal(y, y_check), f"{cond}: rótulos do teste não batem"
        _, ev = np.unique(groups, return_inverse=True)
        folds = cfg["folds"]
        # notas por (modelo, versão); "maior média" = a da regra quando as duas coincidem
        scores = {}
        for m in MODELS:
            top_key = m if best["models"][m]["same"] else m + "_top"
            for v, z, key in (("fixa", zf, m), ("regra", zg, m), ("maior média", zg, top_key)):
                scores[f"{m}:{v}"] = [z[f"{key}_fold{k}"] for k in range(folds)]
        data[cond] = {"y": y, "ev": ev, "scores": scores, "folds": folds, "test_idx": zg["test_idx"], "best": best}

        md += [f"## {clabel}", "", "| Modelo | Configuração | Combinação | Parâmetros | SP máx val | SP máx teste | "
               "Tight P_D / P_F | Medium P_D / P_F | Loose P_D / P_F |", "|---|---|---|---|---|---|---|---|---|"]
        for m in MODELS:
            b = best["models"][m]
            versions = [("fixa", tf, m, b["fixed_combo"], b["fixed_sp_val_mean"], b["fixed_sp_val_sd"]),
                        ("regra 1 EP" + (" = maior média" if b["same"] else ""), tg, m, b["combo"],
                         b["sp_val_mean"], b["sp_val_sd"])]
            if not b["same"]:
                versions.append(("maior média", tg, m + "_top", b["top_combo"], b["top_sp_val"], b["top_sd"]))
            npar = {r["combo"]: r["n_params"] for r in rows if r["model"] == m}
            for kind, t, key, combo, vm, vs in versions:
                kind += " (= fixa)" if (kind != "fixa" and combo == b["fixed_combo"]) else ""
                st = t[key]
                cells = [f"{100 * st[op + '_pd'][0]:.2f} / {100 * st[op + '_pf'][0]:.2f}"
                         for op in ("tight", "medium", "loose")]
                md.append(f"| {SHORT[m]} | {kind} | `{combo}` | {npar[combo]} | {100 * vm:.2f} ± {100 * vs:.2f} | "
                          f"{100 * st['sp_max'][0]:.2f} ± {100 * st['sp_max'][1]:.2f} | " + " | ".join(cells) + " |")
        md += ["", "SP máx val: fase 1 (1 inicialização por fold). Desvios de P_D / P_F em `table.md` de cada pasta.", ""]

        comps = [(f"{m}:regra", f"{m}:fixa") for m in MODELS]
        comps += [(f"{m}:maior média", f"{m}:fixa") for m in MODELS if not best["models"][m]["same"]]
        comps += [("deep_reg:regra", "baseline:regra")]
        if not (best["models"]["deep_reg"]["same"] and best["models"]["baseline"]["same"]):
            comps += [("deep_reg:maior média", "baseline:maior média")]
        for r in paired_rows(scores, y, ev, comps, folds, boot, rng):
            comp_rows.append({"cond": cond, "cond_label": clabel, "family": "condição", "n_family": len(comps), **r})
        print(f"{cond}: comparações pareadas feitas", flush=True)

    for mu_label, (a, b) in CUT_PAIRS.items():            # efeito do corte: mesmos clusters de teste
        da, db = data[a], data[b]
        assert np.array_equal(da["test_idx"], db["test_idx"]) and np.array_equal(da["y"], db["y"])
        assert np.array_equal(da["ev"], db["ev"])
        for v in ("regra", "maior média"):
            scores = {f"{m}:{c}": d["scores"][f"{m}:{v}"] for m in MODELS for c, d in (("2σ", db), ("sem corte", da))}
            comps = [(f"{m}:2σ", f"{m}:sem corte") for m in MODELS]
            for r in paired_rows(scores, da["y"], da["ev"], comps, da["folds"], boot, rng):
                comp_rows.append({"cond": f"{a}→{b}", "cond_label": f"{mu_label}, {v}: 2σ − sem corte",
                                  "family": f"corte ({v})", "n_family": len(comps), **r})

    with open(out / "comparisons.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=comp_rows[0].keys())
        w.writeheader()
        w.writerows(comp_rows)
    md += ["## Comparações pareadas no SP máximo de teste", "",
           "Como em `scripts/paired_test.py`: Δ_k por fold no mesmo teste; t pareado, Nadeau–Bengio e bootstrap por "
           f"evento (B = {boot}); Holm dentro de cada bloco (coluna \"n\").", "",
           "| Bloco | Comparação | ΔSP (pontos) | folds Δ > 0 | p t (Holm) | p NB (Holm) | IC 95 % bootstrap | "
           "p bootstrap (Holm) | n |", "|---|---|---|---|---|---|---|---|---|"]

    def nm(x):
        m, v = x.split(":")
        return f"{SHORT[m]} ({v})" if m in SHORT else v
    for r in comp_rows:
        md.append(f"| {r['cond_label']} | {nm(r['A'])} − {nm(r['B'])} | {100 * r['delta_mean']:+.2f} ± "
                  f"{100 * r['delta_sd']:.2f} | {r['folds_pos']}/5 | {r['p_t_holm']:.1e} | {r['p_nb_holm']:.1e} | "
                  f"[{100 * r['ci_lo']:+.2f}; {100 * r['ci_hi']:+.2f}] | {r['p_boot_holm']:.1e} | {r['n_family']} |")

    # checagem automática das duas frases da conclusão
    sig = lambda r: r["delta_mean"] > 0 and r["p_nb_holm"] < 0.05 and r["p_boot_holm"] < 0.05  # noqa: E731
    md += ["", "## Checagem da conclusão principal", "",
           "Critério: Δ > 0 com p < 0,05 após Holm no Nadeau–Bengio e no bootstrap.", ""]
    for v in ("regra", "maior média"):
        dr_b = {r["cond"]: r for r in comp_rows if r["family"] == "condição" and r["A"] == f"deep_reg:{v}"
                and r["B"] == f"baseline:{v}"}
        if v == "maior média":           # sem linha própria quando as duas escolhas coincidem: vale a da regra
            dr_b = {c: dr_b.get(c) or next(r for r in comp_rows if r["cond"] == c and r["A"] == "deep_reg:regra"
                                           and r["B"] == "baseline:regra") for c in CONDITIONS}
        md.append(f"1. ({v}) DeepNN + Regul. > Baseline: "
                  + "; ".join(f"{CONDITIONS[c]}: {'sim' if sig(r) else 'não'} ({100 * r['delta_mean']:+.2f})"
                              for c, r in dr_b.items()) + ".")
    for v in ("regra", "maior média"):
        md.append(f"2. ({v}) Corte 2σ − sem corte:")
        for r in (r for r in comp_rows if r["family"] == f"corte ({v})"):
            md.append(f"   - {r['cond_label'].split(',')[0]}, {SHORT[r['A'].split(':')[0]]}: "
                      f"{100 * r['delta_mean']:+.2f} (p NB {r['p_nb_holm']:.2g}, p bootstrap {r['p_boot_holm']:.2g})")
    (out / "analysis.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


def run(a):
    os.environ.setdefault("OMP_NUM_THREADS", "1")      # herdado pelos processos de treino
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    from tfdl import grid

    cfg = grid.load_config(a.config)
    if a.folds:
        cfg["protocol"]["folds"] = a.folds
    if a.inits:
        cfg["protocol"]["final_inits"] = a.inits
    if a.max_epochs:
        cfg["protocol"]["max_epochs"] = a.max_epochs
        cfg["ae_pretrain"]["max_epochs"] = min(cfg["ae_pretrain"]["max_epochs"], a.max_epochs)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    env = grid.environment(a.workers)
    print(json.dumps(env, ensure_ascii=False), flush=True)
    timing = {"env": env, "config": cfg["config_path"], "protocol": cfg["protocol"],
              "ae_pretrain": cfg["ae_pretrain"]}

    t0 = time.time()
    cond = grid.load_condition(cfg["data"])
    print(f"{cfg['name']}: {len(cond.y)} clusters, desenvolvimento {len(cond.dev)}, teste {len(cond.test)}", flush=True)
    if a.subsample:
        cond = grid.subsample_events(cond, a.subsample)
        print(f"subamostra {a.subsample}: desenvolvimento {len(cond.dev)}, teste {len(cond.test)}", flush=True)
    elif cfg.get("reference") and not a.no_reference and Path(cfg["reference"], "scores.npz").exists():
        print(grid.check_reference(cond, cfg["reference"]), flush=True)
    timing["load_s"] = time.time() - t0
    log = lambda s: print(s, flush=True)  # noqa: E731

    if a.phase in ("all", "1"):
        t0 = time.time()
        # Fase 1: só o conjunto de desenvolvimento entra (o teste não é passado adiante).
        runs = grid.run_phase1_condition(cond, cfg, workers=a.workers, models=a.models, only_folds=a.only_folds,
                                         limit_combos=a.limit_combos, progress=out / "phase1_runs.jsonl", log=log)
        rows = grid.summarize_grid(runs, cfg, n_in=cond.X.shape[1])
        best = grid.select_best(rows, cfg)
        grid.write_grid(out, rows, best)
        timing["phase1_s"] = time.time() - t0
        timing["phase1_trainings"] = len(runs)
        print((out / "grid.md").read_text(), flush=True)
        for n, b in best["models"].items():
            print(f"{n}: regra 1 EP {b['combo']} ({100 * b['sp_val_mean']:.2f} ± {100 * b['sp_val_sd']:.2f}); "
                  f"maior média {b['top_combo']} ({100 * b['top_sp_val']:.2f} ± {100 * b['top_sd']:.2f}); "
                  f"atual {b['fixed_combo']} ({100 * b['fixed_sp_val_mean']:.2f})", flush=True)
    if a.phase in ("all", "2"):
        t0 = time.time()
        best = json.loads((out / "best.json").read_text())
        results = grid.run_phase2(cond, best, cfg, workers=a.workers, models=a.models, log=log)
        grid.write_final(out, cond, results, cfg, best, extra_config={"env": env})
        timing["phase2_s"] = time.time() - t0
        print((out / "table.md").read_text(), flush=True)
    old = json.loads((out / "timing.json").read_text()) if (out / "timing.json").exists() else {}
    (out / "timing.json").write_text(json.dumps({**old, **timing}, indent=2, ensure_ascii=False, default=str))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", help="condição, ex.: configs/grid/mu0.toml")
    ap.add_argument("--out")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2),
                    help="processos de treino (1 thread cada); 0 = no próprio processo")
    ap.add_argument("--phase", default="all", choices=["all", "1", "2"])
    ap.add_argument("--models", nargs="+", help="só estes modelos (padrão: todos do .toml)")
    ap.add_argument("--folds", type=int, help="[teste rápido] muda o k dos folds")
    ap.add_argument("--only-folds", type=int, nargs="+", help="[medida de tempo] só estes folds na fase 1")
    ap.add_argument("--inits", type=int, help="[teste rápido] inicializações na fase 2")
    ap.add_argument("--max-epochs", type=int, help="[teste rápido] limite de épocas (classificador e pré-treino)")
    ap.add_argument("--limit-combos", type=int, help="[teste rápido] combinações por modelo (a atual sempre entra)")
    ap.add_argument("--subsample", type=float, help="[teste rápido] fração dos eventos mantida")
    ap.add_argument("--no-reference", action="store_true", help="não conferir o teste contra a rodada original")
    ap.add_argument("--analyze", action="store_true", help="análise das quatro condições (ver docstring)")
    ap.add_argument("--grid-root", default="results/grid")
    ap.add_argument("--fixed-root", default="results")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=12345)
    a = ap.parse_args()
    if a.analyze:
        analyze(Path(a.grid_root), Path(a.fixed_root), Path(a.out or Path(a.grid_root) / "analysis"),
                boot=a.boot, seed=a.seed)
    else:
        if not (a.config and a.out):
            ap.error("--config e --out são obrigatórios (ou use --analyze)")
        run(a)


if __name__ == "__main__":
    main()
