#!/usr/bin/env python
"""Análise exploratória dos anéis e classificadores de referência simples.

  python scripts/analise_exploratoria.py rodar    [--only mu0 ...] [--subsample 0.2 --folds 2 --repeats 1]
  python scripts/analise_exploratoria.py analisar [--only ...]
  python scripts/analise_exploratoria.py tudo

``rodar`` (uma condição por vez): lê os dados com ``grid.load_condition`` (mesma seleção, normalização, divisão e
teste do trabalho, conferidos contra a rodada original), faz a exploração **só no desenvolvimento**
(``eda.explore``), ajusta os classificadores de referência em 3 × 5 folds (``eda.fit_references``) e só então os
avalia no teste (``eda.evaluate_references``). Nas condições ⟨µ⟩ = 250 → 300, o diagnóstico de mudança de
distribuição (``eda.shift_diagnostic``) é a exceção rotulada à regra do teste. Saídas em results/eda/<condição>/,
no formato de run_experiments.py (table.md, table.csv, config.json, scores.npz com <modelo>_fold<k>, final.json),
mais exploracao.npz/.json, referencias.json e timing.json.

``analisar``: figuras, tabela de todos os modelos e testes pareados contra as redes (mesmos 15 modelos e teste da
revisão), em results/eda/analise/. Reaproveita ``tfdl.stats`` (bootstrap por evento, t corrigido, Holm) e, de
scripts/analise_revisao.py, a leitura das rodadas (``Run``, que obtém os eventos por ``paired_test.test_groups``) e
o estilo das figuras.

Com ``--subsample`` (teste rápido), o teste muda e as comparações com as redes não são feitas.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import tomllib
from pathlib import Path

import numpy as np

from tfdl import eda, grid, metrics, stats
from tfdl import plotfmt  # noqa: E402

plotfmt.install()                                    # símbolos em mathtext (P_D, R_had, D_KL…)

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analise_revisao as ar  # noqa: E402  (Run, plot_setup, cores, formatação, write_csv)

OUT = Path("results/eda")
CONDITIONS = ar.CONDITIONS
REF_NAMES = {"logreg": "Regressão logística (100 anéis, L2)", "cut_reta": "Corte em R_η",
             "cut_rhad": "Corte em R_had", "cut_eratio": "Corte em E_ratio"}
OPS = ("tight", "medium", "loose")


def load_cfg(path):
    with open(path, "rb") as f:
        return tomllib.load(f)


def folds_for(cond, k, repeats, seed):
    yd, gd = cond.y[cond.dev], cond.groups[cond.dev]
    return [f for r in range(repeats) for f in grid.make_folds(yd, gd, k, seed + r)]


# ================================================================================================ rodar
def run_condition(name, cfg, out_root, subsample=None, folds=None, repeats=None, log=print):
    t0 = time.time()
    ccfg = grid.load_config(cfg["conditions"][name])
    p = cfg["protocol"]
    k, r = folds or p["folds"], repeats or p["repeats"]
    cond = grid.load_condition(ccfg["data"])
    t_load = time.time() - t0
    if subsample:
        cond = grid.subsample_events(cond, subsample, seed=0)
        ref_msg = f"subamostra de {subsample:.0%} dos eventos (teste rápido): sem conferência do teste"
    else:
        ref_msg = grid.check_reference(cond, ccfg["reference"])
    log(f"[{name}] {ref_msg}; desenvolvimento {len(cond.dev)}, teste {len(cond.test)} clusters "
        f"(leitura {t_load:.0f} s)")
    all_folds = folds_for(cond, k, r, p["seed"])
    dd = eda.dev_data(cond)                                    # daqui até evaluate_references: só desenvolvimento
    t1 = time.time()
    ex = eda.explore(dd, all_folds[:k], ks=tuple(cfg["pca"]["k"]), Cs=tuple(cfg["logreg"]["C"]),
                     n_neighbors=cfg["mi"]["n_neighbors"], seed=cfg["mi"]["seed"], n_scatter=cfg["pca"]["n_scatter"],
                     max_iter=cfg["logreg"]["max_iter"])
    t_explore = time.time() - t1
    log(f"[{name}] exploração: {t_explore:.0f} s")
    t1 = time.time()
    fits = eda.fit_references(dd, all_folds, Cs=tuple(cfg["logreg"]["C"]), max_iter=cfg["logreg"]["max_iter"])
    t_fit = time.time() - t1
    log(f"[{name}] referências ajustadas ({len(all_folds)} folds): {t_fit:.0f} s")
    # ---- teste: só aqui (avaliação) e no diagnóstico rotulado
    te = cond.test
    res = eda.evaluate_references(fits, cond.X[te], {v: s[te] for v, s in cond.ds.ss.items()}, cond.y[te], k=k)
    shift = eda.shift_diagnostic(cond) if ccfg["data"].get("test_sig") else None
    out = Path(out_root) / name
    out.mkdir(parents=True, exist_ok=True)
    wcfg = {"data": ccfg["data"], "config_path": ccfg["config_path"],
            "protocol": {"folds": k, "final_repeats": r, "final_inits": 1, "max_epochs": None, "patience": None}}
    grid.write_final(out, cond, res, wcfg, {"rule": "referência (sem grade de rede)"},
                     extra_config={"eda_config": "configs/eda.toml", "subsample": subsample})
    save_exploration(out, ex, shift)
    refs = {m: [{key: f[key] for key in ("fold", "C", "sp_val_by_C", "sign", "auc_val", "thr_sp_val",
                                           "test_at_val_sp_thr") if key in f} for f in rr["folds"]]
            for m, rr in res.items()}
    (out / "referencias.json").write_text(json.dumps(refs, indent=2, ensure_ascii=False, default=float))
    timing = {"env": grid.environment(0), "load_s": t_load, "explore_s": t_explore, "fit_s": t_fit,
              "total_s": time.time() - t0, "folds": k, "repeats": r, "subsample": subsample,
              "n_dev": int(len(cond.dev)), "n_test": int(len(te))}
    (out / "timing.json").write_text(json.dumps(timing, indent=2, ensure_ascii=False))
    for m, rr in res.items():
        v = np.array([f["sp_test_max"] for f in rr["folds"]])
        log(f"[{name}] {REF_NAMES[m]}: SP máx teste {100 * v.mean():.2f} ± {100 * v.std(ddof=1):.2f}")
    log(f"[{name}] total {timing['total_s']:.0f} s → {out}")


def save_exploration(out, ex, shift):
    d = ex["describe"]
    arrs = {}
    for (rep, c), C in d["corr"].items():
        arrs[f"corr_{rep}_{c}"] = C
    for key in ("label_corr", "label_corr_raw", "mi"):
        arrs[key] = d[key]
    for sk in ("stats", "stats_raw"):
        for c, s in d[sk].items():
            for q, v in s.items():
                arrs[f"{sk}_{c}_{q}"] = v
    for z, pz in ex["pca"].items():
        arrs[f"pca_cum_z{int(z)}"] = pz["cum"]
    for z, sc in ex["scatter"].items():
        arrs[f"scatter_z{int(z)}_Z"], arrs[f"scatter_z{int(z)}_y"] = sc["Z"], sc["y"]
        arrs[f"scatter_z{int(z)}_evr"] = sc["evr"]
    if shift:
        for nm in ("250", "300"):
            for c, s in shift[f"stats_{nm}"].items():
                for q, v in s.items():
                    arrs[f"shift_{nm}_{c}_{q}"] = v
            for c, s in shift["proj"][nm].items():
                arrs[f"shift_proj_{nm}_{c}_mean"], arrs[f"shift_proj_{nm}_{c}_sd"] = s["mean"], s["sd"]
        arrs["shift_captured_300"], arrs["shift_captured_250"] = shift["captured_300"], shift["captured_250"]
    np.savez_compressed(out / "exploracao.npz", **arrs)
    summ = {"n": d["n"], "sum_normalized": d["sum_normalized"],
            "corr_mean_offdiag": {f"{rep}/{c}": v for (rep, c), v in d["corr_mean_offdiag"].items()},
            "pca_n_for": {f"z{int(z)}": [{str(t): n for t, n in nf.items()} for nf in pz["n_for"]]
                          for z, pz in ex["pca"].items()},
            "pca_lr": ex["pca_lr"], "shift_n": shift["n"] if shift else None}
    (out / "exploracao.json").write_text(json.dumps(summ, indent=2, ensure_ascii=False, default=float))


def cmd_rodar(a, cfg):
    for name in a.only or cfg["conditions"]:
        run_condition(name, cfg, a.out, a.subsample, a.folds, a.repeats)


# ================================================================================================ analisar
def fold_metric(final_rows, metric):
    return np.array([f[metric] for f in final_rows])


def op_cell(rows, op):
    pd = np.array([f["test"][op]["pd"] for f in rows])
    pf = np.array([f["test"][op]["pf"] for f in rows])
    return f"{ar.pct(pd.mean(), 1)} / {ar.pct(pf.mean(), 1)}"


def model_sources(cfg, root):
    """(rótulo, pasta, chave) de todos os modelos da tabela 6."""
    c = cfg["comparisons"]
    src = [("Corte em E_ratio", root, "cut_eratio"), ("Corte em R_had", root, "cut_rhad"),
           ("Corte em R_η", root, "cut_reta"), ("Regressão logística", root, "logreg"),
           ("Baseline (fixa)", c["fixed"], "baseline"), ("DeepNN (fixa)", c["fixed"], "deep"),
           ("DeepNN + Regul. (fixa)", c["fixed"], "deep_reg"), ("AE + Classif. (fixa)", c["fixed"], "ae"),
           ("Baseline (ajustado)", c["tuned"], "baseline"), ("Baseline + BN (ajustado)", c["tuned"], "baseline_bn"),
           ("DeepNN (ajustada)", c["tuned"], "deep"), ("DeepNN + Regul. (ajustada)", c["tuned"], "deep_reg"),
           ("AE + Classif. (ajustado)", c["tuned"], "ae")]
    return src


def cmd_analisar(a, cfg):
    out = Path(a.out) / "analise"
    out.mkdir(parents=True, exist_ok=True)
    conds = [c for c in (a.only or cfg["conditions"]) if (Path(a.out) / c / "exploracao.npz").exists()]
    E = {c: np.load(Path(a.out) / c / "exploracao.npz") for c in conds}
    J = {c: json.loads((Path(a.out) / c / "exploracao.json").read_text()) for c in conds}
    subsampled = any(json.loads((Path(a.out) / c / "config.json").read_text()).get("subsample") for c in conds)
    fig_correlacao(E, out)
    fig_rotulo(E, out)
    fig_pca(E, J, out, cfg)
    fig_scatter(E, out)
    fig_variancia(E, out)
    fig_deslocamento(E, out)
    md = ["# Análise exploratória dos anéis e classificadores de referência simples", "",
          "Registro, seção 20. Tudo o que é exploração e ajuste usa só o desenvolvimento (treino + validação); o teste "
          "entra só na avaliação final e no diagnóstico de ⟨µ⟩ = 300 (rotulado, descritivo).", ""]
    md += table_exploration(E, J, cfg)
    rows, comp_rows, md_t = table_models(cfg, conds, Path(a.out), subsampled)
    md += md_t
    if not subsampled:
        md_c, comp_rows = comparisons(cfg, conds, Path(a.out), out)
        md += md_c
    (out / "eda.md").write_text("\n".join(md) + "\n")
    ar.write_csv(out / "tabela_modelos.csv", rows)
    if comp_rows:
        ar.write_csv(out / "comparacoes.csv", comp_rows)
    print("\n".join(md))
    print(f"→ {out}/eda.md")


def table_exploration(E, J, cfg):
    md = ["## Exploração (só desenvolvimento)", "",
          "| Condição | Σ normalizados (média; mín) | Anel dominante × demais: sem normalizar → normalizados "
          "(todos / elétrons / jatos) | Pares com correlação < 0: sem normalizar → normalizados (todos) | "
          "Média fora da diagonal (todos) | Componentes para 90 / 95 / 99 % (normalizados) | (z-score) |",
          "|---|---|---|---|---|---|---|"]
    for c in E:
        j = J[c]
        co = j["corr_mean_offdiag"]
        e = E[c]
        dom = ring_names()[int(np.argmax(e["stats_todos_mean"]))]
        cc = f"{dom}: " + " / ".join(f"{dominant_corr(e, 'sem_normalizar', k):+.2f} → "
                                     f"{dominant_corr(e, 'normalizados', k):+.2f}" for k in ("todos", "eletrons", "jatos"))
        nf_ = (f"{100 * neg_frac(e['corr_sem_normalizar_todos']):.0f} % → "
               f"{100 * neg_frac(e['corr_normalizados_todos']):.0f} %")
        mo = f"{co['sem_normalizar/todos']:+.3f} → {co['normalizados/todos']:+.3f}"
        nf = {}
        for z in ("z0", "z1"):
            arr = np.array([[f[t] for t in ("0.9", "0.95", "0.99")] for f in j["pca_n_for"][z]])
            nf[z] = " / ".join(f"{m:.0f}" + (f" ± {s:.0f}" if s > 0.5 else "") for m, s in zip(arr.mean(0),
                                                                                             arr.std(0, ddof=1)))
        md.append(f"| {CONDITIONS[c]} | {j['sum_normalized']['mean']:.3f}; {j['sum_normalized']['min']:.3f} | {cc} | "
                  f"{nf_} | {mo} | {nf['z0']} | {nf['z1']} |")
    nfold = len({r["fold"] for r in J[next(iter(E))]["pca_lr"]})
    md += ["", "**SP máximo de validação da regressão logística sobre as k primeiras componentes** (média ± desvio "
           f"entre os {nfold} folds da repetição 0; PCA ajustada no treino de cada fold):", ""]
    ks = cfg["pca"]["k"]
    md += ["| Condição | Entrada da PCA | " + " | ".join(f"k = {k}" for k in ks) + " |",
           "|---|---|" + "---|" * len(ks)]
    for c in E:
        rows = J[c]["pca_lr"]
        for z in (False, True):
            cells = []
            for k in ks:
                v = np.array([r["sp_val"] for r in rows if r["standardize"] == z and r["k"] == k])
                ve = np.mean([r["var_explained"] for r in rows if r["standardize"] == z and r["k"] == k])
                cells.append(f"{ar.pct(v.mean())} ± {ar.pct(v.std(ddof=1))} ({100 * ve:.0f} %)")
            md.append(f"| {CONDITIONS[c]} | {'z-score' if z else 'normalizados'} | " + " | ".join(cells) + " |")
    md += ["", "(Entre parênteses: variância explicada acumulada pelas k componentes.)", ""]
    md += ["**Anéis mais informativos** (desenvolvimento; ponto-bisserial r e informação mútua IM em nats):", "",
           "| Condição | 5 maiores |r| | 5 maiores IM | Correlação de Spearman entre |r| e IM |", "|---|---|---|---|"]
    from scipy.stats import spearmanr
    names = ring_names()
    for c in E:
        r, mi = E[c]["label_corr"], E[c]["mi"]
        ok = np.isfinite(r)
        top_r = np.argsort(-np.nan_to_num(np.abs(r), nan=-1))[:5]
        top_mi = np.argsort(-mi)[:5]
        rho = spearmanr(np.abs(r[ok]), mi[ok]).statistic
        md.append(f"| {CONDITIONS[c]} | " + ", ".join(f"{names[i]} ({r[i]:+.2f})" for i in top_r) + " | " +
                  ", ".join(f"{names[i]} ({mi[i]:.2f})" for i in top_mi) + f" | {rho:.2f} |")
    md.append("")
    return md


CLASS_LABEL = {"todos": "todos", "eletrons": "elétrons", "jatos": "jatos"}


def neg_frac(C):
    off = C[~np.eye(len(C), dtype=bool)]
    off = off[np.isfinite(off)]
    return float((off < 0).mean())


def dominant_corr(e, rep, cl):
    """Correlação média do anel dominante (maior fração média da energia, todos os clusters) com os demais."""
    C = e[f"corr_{rep}_{cl}"]
    dom = int(np.argmax(e["stats_todos_mean"]))
    return float(np.nanmean(np.delete(C[dom], dom)))


def ring_names():
    names = []
    for lay, n in eda.LAYERS:
        names += [f"{lay}.{i}" for i in range(n)]
    return names


def table_models(cfg, conds, root, subsampled):
    md = ["## Todos os modelos no teste", "",
          "SP máximo de teste (média ± desvio entre os modelos: 15 = 3 × 5 folds) e P_D / P_F (%) com os limiares "
          "calibrados na validação. Redes: configuração fixa (artigo, retreinada na ablação) e ajustada (grid "
          "rodada 2, regra do um erro-padrão). Para as referências, a última coluna dá o SP no limiar de SP "
          "máximo escolhido na validação (corte usável; as redes só têm o SP máximo do teste).", ""]
    rows = []
    for c in conds:
        md += [f"### {CONDITIONS[c]}", "",
               "| Modelo | SP máx teste | Tight P_D / P_F | Medium P_D / P_F | Loose P_D / P_F | SP no limiar da val. |",
               "|---|---|---|---|---|---|"]
        for lab, src, key in model_sources(cfg, root):
            if subsampled and src != root:
                continue
            fj = Path(src) / c / "final.json"
            if not fj.exists():
                continue
            fr = json.loads(fj.read_text())[key]
            sp = fold_metric(fr, "sp_test_max")
            extra = ""
            if src == root:
                v = np.array([f["test_at_val_sp_thr"]["sp"] for f in json.loads(
                    (Path(src) / c / "referencias.json").read_text())[key]])
                extra = f"{ar.pct(v.mean())} ± {ar.pct(v.std(ddof=1))}"
            md.append(f"| {lab} | {ar.pct(sp.mean())} ± {ar.pct(sp.std(ddof=1))} | " +
                      " | ".join(op_cell(fr, op) for op in OPS) + f" | {extra} |")
            rows.append({"cond": c, "model": lab, "key": key, "source": str(src), "sp_test_max": sp.mean(),
                         "sp_sd": sp.std(ddof=1), "n_models": len(sp),
                         **{f"{op}_{q}": np.mean([f["test"][op][q] for f in fr]) for op in OPS for q in ("pd", "pf")}})
        md.append("")
    return rows, [], md


PAIRS = [("baseline_fixa", "logreg"), ("baseline_ajustado", "logreg"), ("deep_reg_fixa", "logreg"),
         ("deep_reg_ajustada", "logreg"), ("logreg", "cut_reta")]
PAIR_LABEL = {"logreg": "Regressão logística", "cut_reta": "Corte em R_η", "cut_rhad": "Corte em R_had",
              "cut_eratio": "Corte em E_ratio", "baseline_fixa": "Baseline (fixa)",
              "baseline_ajustado": "Baseline (ajustado)", "baseline_bn_ajustado": "Baseline + BN (ajustado)",
              "deep_reg_fixa": "DeepNN + Regul. (fixa)", "deep_reg_ajustada": "DeepNN + Regul. (ajustada)"}


def comparisons(cfg, conds, root, out):
    c = cfg["comparisons"]
    src = {"logreg": (root, "logreg"), "cut_reta": (root, "cut_reta"), "cut_rhad": (root, "cut_rhad"),
           "cut_eratio": (root, "cut_eratio"), "baseline_fixa": (c["fixed"], "baseline"),
           "baseline_ajustado": (c["tuned"], "baseline"), "baseline_bn_ajustado": (c["tuned"], "baseline_bn"),
           "deep_reg_fixa": (c["fixed"], "deep_reg"), "deep_reg_ajustada": (c["tuned"], "deep_reg")}
    md = ["## Comparações pareadas (SP máximo de teste)", "",
          f"Δ = A − B, pareado modelo a modelo (os mesmos 15 folds e sementes) e evento a evento. t pareado com a "
          f"correção de Nadeau–Bengio (J = 15, ρ = {c['rho']}; heurística aqui) e bootstrap por evento "
          f"(B = {c['boot']}); Holm sobre as 5 comparações de cada condição. Baseline + BN (ajustado) − regressão "
          "logística entra como contexto, só com o IC.", "",
          "| Condição | Comparação | Δ (pontos) | ± (modelos) | Δ > 0 | IC 95 % (bootstrap) | p t corrigido (Holm) | "
          "p bootstrap (Holm) |", "|---|---|---|---|---|---|---|---|"]
    rows, ci_rows = [], []
    for cond in conds:
        runs = {k: ar.Run(Path(s) / cond) for k, s in {"eda": root, "fixed": c["fixed"], "tuned": c["tuned"]}.items()}
        base = runs["eda"]
        for nm, r in runs.items():
            assert np.array_equal(r.z["test_idx"], base.z["test_idx"]) and np.array_equal(r.y, base.y), \
                f"{cond}: teste de {r.path} difere do da análise exploratória"
        n = min(r.n for r in runs.values())
        pick = {"eda": runs["eda"], c["fixed"]: runs["fixed"], c["tuned"]: runs["tuned"]}
        scores, thr = {}, {}
        for m, (s, key) in src.items():
            run = pick["eda" if Path(s) == root else s]
            scores[m] = run.scores(key, n)
            thr[m] = run.thresholds(key, n)
        t0 = time.time()
        point, boot = stats.bootstrap_draws(scores, base.y, base.events(), c["boot"], c["boot_seed"], thr)
        print(f"bootstrap {cond}: {time.time() - t0:.0f} s", flush=True)
        for row in stats.summarize_models(point, boot):
            if row["metric"] in ("sp_max", "auc", "pf_tight", "pd_tight"):
                ci_rows.append({"cond": cond, **row})
        fam = []
        for A, Bm in PAIRS + [("baseline_bn_ajustado", "logreg")]:
            ct = stats.contrast(point, boot, {A: 1, Bm: -1}, "sp_max")
            t, p_t, _ = stats.corrected_ttest(ct["d_folds"], c["rho"])
            ct.pop("d_folds")
            fam.append({"cond": cond, "A": A, "B": Bm, "p_t": p_t, "t": t, **ct})
        main = fam[:len(PAIRS)]
        for key in ("p_t", "p_boot"):
            for r_, adj in zip(main, stats.holm([r_[key] for r_ in main])):
                r_[key + "_holm"] = adj
        for r_ in fam:
            ph = (f"{ar.pfmt(r_['p_t_holm'])} | {ar.pfmt(r_['p_boot_holm'])}" if "p_t_holm" in r_ else "— | —")
            md.append(f"| {CONDITIONS[cond]} | {PAIR_LABEL[r_['A']]} − {PAIR_LABEL[r_['B']]} | {ar.spct(r_['delta'])} | "
                      f"{ar.pct(r_['sd_folds'])} | {r_['folds_pos']}/{r_['n_models']} | [{ar.spct(r_['ci_lo'])}; "
                      f"{ar.spct(r_['ci_hi'])}] | {ph} |")
        rows += fam
    ar.write_csv(out / "ic_modelos.csv", ci_rows)
    md += ["", "**Quanto do ganho das redes sobre o modelo linear sobra depois do ajuste do Baseline** (pontos de SP "
           "máximo de teste; G = DeepNN + Regul. ajustada − regressão logística):", "",
           "| Condição | Baseline fixa − RL | Baseline ajustado − RL | Baseline + BN ajustado − RL | G | "
           "Fração de G que o Baseline ajustado já alcança |", "|---|---|---|---|---|---|"]
    for cond in conds:
        d = {(r_["A"], r_["B"]): r_["delta"] for r_ in rows if r_["cond"] == cond}
        G = d[("deep_reg_ajustada", "logreg")]
        bl = d[("baseline_ajustado", "logreg")]
        frac = f"{100 * bl / G:.0f} %" if G > 0 else "— (G ≤ 0)"
        md.append(f"| {CONDITIONS[cond]} | {ar.spct(d[('baseline_fixa', 'logreg')])} | {ar.spct(bl)} | "
                  f"{ar.spct(d[('baseline_bn_ajustado', 'logreg')])} | {ar.spct(G)} | {frac} |")
    md.append("")
    fig_referencias(ci_rows, conds, out)
    return md, rows


# ================================================================================================ figuras
def _layer_marks(ax, axis="x", labels=True, lw=0.6, color=None):
    e = eda.layer_edges()
    for b in e[1:-1]:
        (ax.axvline if axis == "x" else ax.axhline)(b - 0.5, color=color or ar.MUTED, lw=lw, alpha=0.8)
    if labels:                     # as 3 camadas hadrônicas (4 anéis cada) levam um rótulo só, para não sobrepor
        mids = [(e[i] + e[i + 1] - 1) / 2 for i in range(4)] + [(e[4] + e[7] - 1) / 2]
        names = [n for n, _ in eda.LAYERS[:4]] + ["HAD1–3"]
        if axis == "x":
            ax.set_xticks(mids, names, fontsize=7)
        else:
            ax.set_yticks(mids, names, fontsize=7)


def fig_correlacao(E, out):
    plt = ar.plot_setup()
    import matplotlib
    cmap = matplotlib.colormaps["RdBu_r"].copy()
    cmap.set_bad("#bdbcb8")
    for c, e in E.items():
        fig, axes = plt.subplots(2, 3, figsize=(17, 10.5))
        for i, rep in enumerate(("sem_normalizar", "normalizados")):
            for j, cl in enumerate(("todos", "eletrons", "jatos")):
                ax = axes[i, j]
                C = e[f"corr_{rep}_{cl}"]
                im = ax.imshow(C, cmap=cmap, vmin=-1, vmax=1, interpolation="nearest")
                ax.grid(False)
                _layer_marks(ax, "x", lw=0.5, color="#333333")
                _layer_marks(ax, "y", lw=0.5, color="#333333")
                dom = int(np.argmax(e["stats_todos_mean"]))
                ax.set_title(f"{'Sem normalizar' if i == 0 else 'Normalizados'}, {CLASS_LABEL[cl]}\n"
                             f"{ring_names()[dom]} × demais {np.nanmean(np.delete(C[dom], dom)):+.2f} · "
                             f"pares < 0: {100 * neg_frac(C):.0f} %", loc="left", fontsize=9)
        fig.colorbar(im, ax=axes, shrink=0.6, label="correlação de Pearson")
        fig.suptitle(f"{CONDITIONS[c]}: correlação entre anéis (desenvolvimento). Linhas: limites das camadas "
                     "(CaloRings: PS 8, EM1 64, EM2 8, EM3 8, HAD 4 + 4 + 4). Cinza: anel constante.", x=0.01,
                     ha="left", fontsize=11, color=ar.MUTED)
        fig.savefig(out / f"fig_correlacao_{c}.png", dpi=110, bbox_inches="tight")
        plt.close(fig)


def fig_rotulo(E, out):
    plt = ar.plot_setup()
    fig, axes = plt.subplots(len(E), 2, figsize=(16, 2.9 * len(E)), squeeze=False)
    x = np.arange(100)
    for i, (c, e) in enumerate(E.items()):
        r, mi = e["label_corr"], e["mi"]
        ax = axes[i, 0]
        col = np.where(np.nan_to_num(r) >= 0, ar.COLORS[0], ar.COLORS[1])
        ax.bar(x, np.nan_to_num(r), color=col, width=0.85)
        ax.axhline(0, color=ar.MUTED, lw=0.6)
        ax.set_ylabel("r ponto-bisserial")
        ax.set_title(f"{CONDITIONS[c]}: correlação com o rótulo (azul: maior nos elétrons; laranja: nos jatos)",
                     loc="left", fontsize=10)
        _layer_marks(ax)
        ax = axes[i, 1]
        ax.bar(x, mi, color=ar.COLORS[2], width=0.85)
        ax.set_ylabel("informação mútua (nats)")
        ax.set_title(f"{CONDITIONS[c]}: informação mútua com o rótulo (dependência não linear)", loc="left",
                     fontsize=10)
        _layer_marks(ax)
    fig.suptitle("Cada anel sozinho × rótulo, no desenvolvimento. Linhas: limites das camadas.", x=0.01, ha="left",
                 fontsize=11, color=ar.MUTED)
    fig.tight_layout()
    fig.savefig(out / "fig_rotulo.png", dpi=110)
    plt.close(fig)


def fig_pca(E, J, out, cfg):
    plt = ar.plot_setup()
    fig, axes = plt.subplots(len(E), 2, figsize=(14, 3.6 * len(E)), squeeze=False)
    ks = cfg["pca"]["k"]
    for i, (c, e) in enumerate(E.items()):
        ax = axes[i, 0]
        for zi, z in enumerate((0, 1)):
            cum = e[f"pca_cum_z{z}"].mean(0)
            ax.plot(np.arange(1, len(cum) + 1), 100 * cum, marker=ar.MARKERS[zi], ms=4, markevery=[0, 1, 3, 7, 15, 31],
                    color=ar.COLORS[zi * 2], lw=2, label="normalizados" if z == 0 else "z-score")
        for t in (90, 95, 99):
            ax.axhline(t, color=ar.GRID, lw=1, zorder=0)
            ax.text(101, t, f"{t} %", fontsize=8, color=ar.MUTED, va="center")
        ax.set_xscale("log")
        ax.set_xlabel("nº de componentes")
        ax.set_ylabel("variância explicada acumulada (%)")
        ax.set_title(f"{CONDITIONS[c]}: PCA (treino de cada fold, média)", loc="left", fontsize=10)
        ax.legend(loc="lower right", fontsize=9)
        ax = axes[i, 1]
        rows = J[c]["pca_lr"]
        for zi, z in enumerate((False, True)):
            m = np.array([np.mean([r["sp_val"] for r in rows if r["standardize"] == z and r["k"] == k]) for k in ks])
            s = np.array([np.std([r["sp_val"] for r in rows if r["standardize"] == z and r["k"] == k], ddof=1)
                          for k in ks])
            ax.errorbar(ks, 100 * m, yerr=100 * s, marker=ar.MARKERS[zi], color=ar.COLORS[zi * 2], ms=6, lw=2,
                        capsize=0, mec=ar.SURFACE, label="normalizados" if not z else "z-score")
        ax.set_xscale("log", base=2)
        ax.set_xticks(ks, [str(k) for k in ks])
        ax.set_xlabel("k primeiras componentes")
        ax.set_ylabel("SP máx de validação (%)")
        ax.set_title(f"{CONDITIONS[c]}: regressão logística sobre as k componentes", loc="left", fontsize=10)
        ax.legend(loc="lower right", fontsize=9)
    fig.suptitle("Variância explicada × separação: a PCA não usa o rótulo. Tudo no desenvolvimento; ± = desvio "
                 "entre os 5 folds.", x=0.01, ha="left", fontsize=11, color=ar.MUTED)
    fig.tight_layout()
    fig.savefig(out / "fig_pca.png", dpi=110)
    plt.close(fig)


def fig_scatter(E, out):
    plt = ar.plot_setup()
    fig, axes = plt.subplots(2, len(E), figsize=(4.4 * len(E), 8.4), squeeze=False)
    for j, (c, e) in enumerate(E.items()):
        for i, z in enumerate((0, 1)):
            ax = axes[i, j]
            Z, y, evr = e[f"scatter_z{z}_Z"], e[f"scatter_z{z}_y"], e[f"scatter_z{z}_evr"]
            for k_, (cls, lab) in enumerate(((0, "jatos"), (1, "elétrons"))):
                m = y == cls
                ax.scatter(Z[m, 0], Z[m, 1], s=5, alpha=0.35, color=ar.COLORS[1 - k_], marker=ar.MARKERS[1 - k_],
                           label=lab, linewidths=0)
            ax.set_xlabel(f"PC1 ({100 * evr[0]:.0f} % da variância)")
            ax.set_ylabel(f"PC2 ({100 * evr[1]:.0f} %)")
            ax.set_title(f"{CONDITIONS[c]}, {'normalizados' if z == 0 else 'z-score'}", loc="left", fontsize=10)
            if i == 0 and j == 0:
                ax.legend(loc="best", fontsize=9, markerscale=3)
    fig.suptitle("PC1 × PC2 da validação do 1º fold (PCA ajustada no treino dele); até 2000 pontos por classe.",
                 x=0.01, ha="left", fontsize=11, color=ar.MUTED)
    fig.tight_layout()
    fig.savefig(out / "fig_pc1_pc2.png", dpi=110)
    plt.close(fig)


def fig_variancia(E, out):
    plt = ar.plot_setup()
    fig, axes = plt.subplots(2, len(E), figsize=(4.6 * len(E), 7.5), squeeze=False)
    x = np.arange(100)
    for j, (c, e) in enumerate(E.items()):
        diag = "shift_300_eletrons_var" in e.files
        for i, q in enumerate(("var", "zero_frac")):
            ax = axes[i, j]
            for k_, (cl, lab) in enumerate((("eletrons", "elétrons"), ("jatos", "jatos"))):
                pre = "shift_250" if diag else "stats"
                ax.plot(x, e[f"{pre}_{cl}_{q}"], color=ar.COLORS[k_], lw=1.6,
                        label=f"{lab}, ⟨µ⟩ = 250 (desenv.)" if diag else lab)
                if diag:
                    ax.plot(x, e[f"shift_300_{cl}_{q}"], color=ar.COLORS[k_], lw=1.2, ls="--",
                            label=f"{lab}, ⟨µ⟩ = 300 (teste; diagnóstico descritivo)")
            if q == "var":
                ax.set_yscale("log")
                ax.set_ylabel("variância do anel normalizado")
            else:
                ax.set_ylabel("fração de valores = 0")
                ax.set_ylim(-0.02, 1.02)
            _layer_marks(ax)
            if i == 0:
                ax.set_title(CONDITIONS[c], loc="left", fontsize=10)
            first_diag = diag and not any("shift_300_eletrons_var" in E[c2].files for c2 in list(E)[:j])
            if i == 1 and (j == 0 or first_diag):       # uma legenda por tipo de painel
                ax.legend(fontsize=7, loc="center left")
    fig.suptitle("Variância e fração de zeros por anel, por classe (desenvolvimento). Tracejado: teste ⟨µ⟩ = 300, só "
                 "para descrever a mudança de distribuição; nenhuma escolha usa essa curva.", x=0.01, ha="left",
                 fontsize=11, color=ar.MUTED)
    fig.tight_layout()
    fig.savefig(out / "fig_variancia_zeros.png", dpi=110)
    plt.close(fig)


def fig_deslocamento(E, out):
    ds = {c: e for c, e in E.items() if "shift_captured_300" in e.files}
    if not ds:
        return
    plt = ar.plot_setup()
    fig, axes = plt.subplots(len(ds), 2, figsize=(13, 3.8 * len(ds)), squeeze=False)
    for i, (c, e) in enumerate(ds.items()):
        ax = axes[i, 0]
        for k_, nm in enumerate(("250", "300")):
            cur = e[f"shift_captured_{nm}"]
            ax.plot(np.arange(1, 101), 100 * cur, color=ar.COLORS[k_ * 2], marker=ar.MARKERS[k_], ms=4,
                    markevery=[0, 1, 3, 7, 15, 31], lw=2,
                    label="⟨µ⟩ = 250 (desenvolvimento)" if nm == "250" else "⟨µ⟩ = 300 (teste, diagnóstico)")
        ax.set_xscale("log")
        ax.set_xlabel("k primeiras componentes da PCA de ⟨µ⟩ = 250")
        ax.set_ylabel("variância captada (%)")
        ax.set_title(f"{CONDITIONS[c]}: quanto as componentes de 250 descrevem 300", loc="left", fontsize=10)
        ax.legend(fontsize=9, loc="lower right")
        ax = axes[i, 1]
        for k_, (cl, lab) in enumerate((("eletrons", "elétrons"), ("jatos", "jatos"))):
            for nm, off, mk in (("250", -0.12, "o"), ("300", 0.12, "s")):
                m, s = e[f"shift_proj_{nm}_{cl}_mean"][:2], e[f"shift_proj_{nm}_{cl}_sd"][:2]
                ax.errorbar(np.arange(2) + off + 0.03 * (k_ * 2 - 1), m, yerr=s, fmt=mk, color=ar.COLORS[k_], ms=7,
                            capsize=0, lw=2, mec=ar.SURFACE, label=f"{lab}, ⟨µ⟩ = {nm}")
        ax.set_xticks([0, 1], ["PC1", "PC2"])
        ax.set_ylabel("projeção (média ± desvio)")
        ax.set_title(f"{CONDITIONS[c]}: projeção na PCA ajustada em 250", loc="left", fontsize=10)
        ax.legend(fontsize=8, ncol=2)
    fig.suptitle("Diagnóstico rotulado da mudança ⟨µ⟩ = 250 → 300: descritivo, usa o teste, nenhuma escolha feita "
                 "a partir dele.", x=0.01, ha="left", fontsize=11, color=ar.MUTED)
    fig.tight_layout()
    fig.savefig(out / "fig_deslocamento_250_300.png", dpi=110)
    plt.close(fig)


def fig_referencias(ci_rows, conds, out):
    plt = ar.plot_setup()
    order = ["cut_eratio", "cut_rhad", "cut_reta", "logreg", "baseline_fixa", "baseline_ajustado",
             "baseline_bn_ajustado", "deep_reg_fixa", "deep_reg_ajustada"]
    color = {m: (ar.COLORS[1] if m.startswith("cut") else ar.COLORS[3] if m == "logreg" else
                 ar.COLORS[0] if m.startswith("baseline") else ar.COLORS[2]) for m in order}
    marker = {m: (ar.MARKERS[1] if m.startswith("cut") else ar.MARKERS[3] if m == "logreg" else
                  ar.MARKERS[0] if m.startswith("baseline") else ar.MARKERS[2]) for m in order}
    fig, axes = plt.subplots(1, len(conds), figsize=(4.4 * len(conds), 5.2), squeeze=False, sharey=True)
    for j, c in enumerate(conds):
        ax = axes[0, j]
        for i, m in enumerate(order):
            r = next(r for r in ci_rows if r["cond"] == c and r["model"] == m and r["metric"] == "sp_max")
            ax.errorbar(100 * r["point"], i, xerr=[[100 * (r["point"] - r["ci_lo"])], [100 * (r["ci_hi"] - r["point"])]],
                        fmt=marker[m], color=color[m], ms=7, lw=1.5, capsize=0, mec=ar.SURFACE)
            ax.errorbar(100 * r["point"], i, xerr=100 * r["sd_folds"], fmt="none", color=color[m], lw=4, capsize=0)
        ax.set_yticks(range(len(order)), [PAIR_LABEL[m] for m in order])
        ax.set_title(CONDITIONS[c], loc="left", fontsize=10)
        ax.set_xlabel("SP máximo de teste (%)")
    fig.suptitle("Classificadores de referência simples × redes. Ponto: média dos 15 modelos; barra grossa: ± desvio "
                 "entre modelos; fina: IC 95 % bootstrap do teste.", x=0.01, ha="left", fontsize=11, color=ar.MUTED)
    fig.tight_layout()
    fig.savefig(out / "fig_referencias.png", dpi=110)
    plt.close(fig)


# ================================================================================================ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["rodar", "analisar", "tudo"])
    ap.add_argument("--config", default="configs/eda.toml")
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--only", nargs="+", choices=list(CONDITIONS))
    ap.add_argument("--subsample", type=float, help="fração dos eventos (teste rápido)")
    ap.add_argument("--folds", type=int)
    ap.add_argument("--repeats", type=int)
    a = ap.parse_args()
    cfg = load_cfg(a.config)
    if a.cmd in ("rodar", "tudo"):
        cmd_rodar(a, cfg)
    if a.cmd in ("analisar", "tudo"):
        cmd_analisar(a, cfg)


if __name__ == "__main__":
    main()
