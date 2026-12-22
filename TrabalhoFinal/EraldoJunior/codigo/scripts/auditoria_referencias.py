#!/usr/bin/env python
"""Auditoria dos dados e as referências que faltavam: dummy e gradient boosting.

  python scripts/auditoria_referencias.py rodar    [--only mu0 ...] [--workers 12] [--subsample 0.2 --folds 2 --repeats 1]
  python scripts/auditoria_referencias.py analisar [--only ...]
  OMP_NUM_THREADS=1 python scripts/auditoria_referencias.py custo
  python scripts/auditoria_referencias.py tese     # análise do protocolo da tese (item C; treino por variantes.py)

``rodar`` (uma condição por vez; dados, seleção, normalização, divisão e teste de ``grid.load_condition``,
conferidos contra a rodada original):

A. integridade (``auditoria.integrity``, exceção rotulada: olha o teste, sem notas de modelo): o que a seleção remove
   (lendo os NTUPLEs antes de completar os anéis com zeros), tipos, cardinalidade, NaN, infinitos, sentinelas, de onde
   vem cada zero (geometria, corte 2σ, preenchimento), Σ|r|, duplicatas; divisão (eventos e blocos de geração
   compartilhados, quase-duplicatas); assimetria e curtose por anel e por classe e E_T, η por classe, **só no
   desenvolvimento**;
B. referências (dummy "prior" e "stratified", gradient boosting) em 3 × 5 folds, ajustadas e escolhidas só no
   desenvolvimento (``auditoria.fit_fold``) e avaliadas no teste no fim (``auditoria.evaluate_fold``).

``analisar``: ``auditoria.md``, tabelas, figuras e testes pareados contra a regressão logística e as redes,
com os mesmos 15 modelos, o mesmo teste e o mesmo bootstrap por evento. ``custo``: tamanho e tempo de inferência do
gradient boosting, no formato do custo de inferência das redes. ``tese``: o protocolo da tese (até 5000 épocas, 10 inicializações, Xavier)
contra o do artigo e o ajustado.
"""
from __future__ import annotations

import argparse
import csv
import json
import multiprocessing as mp
import os
import sys
import time
import tomllib
from pathlib import Path

import numpy as np

from tfdl import auditoria as au, data, eda, grid, metrics, stats
from tfdl import plotfmt  # noqa: E402

plotfmt.install()                                    # símbolos em mathtext (P_D, R_had, D_KL…)

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analise_revisao as ar  # noqa: E402  (Run, plot_setup, cores, formatação, write_csv)

OUT = Path("results/auditoria")
CONDITIONS = ar.CONDITIONS
OTHER_RINGS = {"std": "l0", "l0": "std"}
NAMES = {"dummy_prior": "Dummy prior (nota constante)", "dummy_stratified": "Dummy stratified (nota aleatória)",
         "hgb": "Gradient boosting (100 anéis)", "logreg": "Regressão logística", "cut_reta": "Corte em R_η",
         "cut_eratio": "Corte em E_ratio", "baseline_fixa": "Baseline (artigo)", "baseline_ajustado": "Baseline (ajustado)",
         "baseline_bn_ajustado": "Baseline + BN (ajustado)", "deep_fixa": "DeepNN (artigo)",
         "deep_ajustada": "DeepNN (ajustada)", "deep_reg_fixa": "DeepNN + Regul. (artigo)",
         "deep_reg_ajustada": "DeepNN + Regul. (ajustada)", "ae_fixa": "AE + Classif. (artigo)",
         "ae_ajustado": "AE + Classif. (ajustado)", "baseline_tese": "Baseline (protocolo da tese)",
         "baseline_bn_tese": "Baseline + BN (protocolo da tese)", "deep_reg_tese": "DeepNN + Regul. (protocolo da tese)",
         "baseline_bn_fixa": "Baseline + BN (artigo)"}


def load_cfg(path):
    with open(path, "rb") as f:
        return tomllib.load(f)


def folds_for(cond, k, repeats, seed):
    yd, gd = cond.y[cond.dev], cond.groups[cond.dev]
    return [f for r in range(repeats) for f in grid.make_folds(yd, gd, k, seed + r)]


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.generic):
        return o.item()
    return o


def blocks(paths):
    """Bloco de geração de cada arquivo (zee_0008.NTUPLE.root → ('zee', 8)): o mesmo bloco em µ diferentes é o mesmo
    evento gerado (mesma semente), com outro empilhamento."""
    out = set()
    for p in data._expand(paths or []):
        sample, num = Path(p).name.split(".")[0].rsplit("_", 1)
        out.add((sample, int(num)))
    return out


def other_version(d):
    """Os mesmos clusters, na outra versão dos anéis (sem corte ↔ 2σ), na ordem de ``grid.load_condition``."""
    o = OTHER_RINGS[d["rings"]]
    ds = data.select(data.load_signal_background(d["sig"], d["bkg"], rings=o), et_min=d["et_min"])
    if d.get("test_sig"):
        te = data.select(data.load_signal_background(d["test_sig"], d["test_bkg"], rings=o), et_min=d["et_min"])
        te.group = te.group + grid.INDEPENDENT_TEST_OFFSET           # como em grid.load_condition
        ds = data.Dataset.concat([ds, te])
    return ds


# ================================================================================================ rodar
_G = {}


def _fold_task(j):
    """Um fold: ajuste só com o desenvolvimento (_G['X'], _G['y']); depois avaliação no teste."""
    t0 = time.time()
    tr, va = _G["folds"][j]
    fold = au.fit_fold(_G["X"], _G["y"], tr, va, _G["cfg"], seed=_G["seed"] + j)
    t_fit = time.time() - t0
    return j, au.evaluate_fold(fold, _G["X_test"], _G["y_test"], j, _G["k"]), t_fit


def run_condition(name, cfg, out_root, subsample=None, folds=None, repeats=None, workers=1, log=print,
                  audit_only=False):
    t0 = time.time()
    ccfg = grid.load_config(cfg["conditions"][name])
    d = ccfg["data"]
    p = cfg["protocol"]
    k, r = folds or p["folds"], repeats or p["repeats"]
    cond = grid.load_condition(d)
    t_load = time.time() - t0
    if subsample:
        cond = grid.subsample_events(cond, subsample, seed=0)
        ref_msg = f"subamostra de {subsample:.0%} dos eventos (teste rápido): sem conferência do teste"
    else:
        ref_msg = grid.check_reference(cond, ccfg["reference"])
    log(f"[{name}] {ref_msg}; desenvolvimento {len(cond.dev)}, teste {len(cond.test)} clusters")
    A = {"condition": name, "rings": d["rings"]}

    # ---- A. integridade (exceção rotulada: condição inteira, sem notas de modelo)
    t1 = time.time()
    samples = {"sig": d["sig"], "bkg": d["bkg"]}
    if d.get("test_sig"):
        samples.update(test_sig=d["test_sig"], test_bkg=d["test_bkg"])
    A["selection"] = {s: au.selection_audit(au.raw_inventory(paths, d["rings"]), d["et_min"])
                      for s, paths in samples.items()}
    integ = au.integrity(cond)
    other = other_version(d)
    assert np.array_equal(other.et, cond.ds.et) and np.array_equal(other.group, cond.groups), "outra versão difere"
    raw_std, raw_l0 = (cond.ds.rings, other.rings) if d["rings"] == "std" else (other.rings, cond.ds.rings)
    short = sum(a["kept_ring_len_not_100"] for a in A["selection"].values())
    A["zero_origin"] = au.zero_origin(raw_std, raw_l0, cond.y, short)
    arrays = {k_: integ.pop(k_) for k_ in ("n_unique_dev", "frac_zero_dev", "frac_negative_dev")}
    nun = arrays["n_unique_dev"]
    integ["n_unique_dev_summary"] = {"min": int(nun.min()), "median": float(np.median(nun)), "max": int(nun.max()),
                                     "n_dev": int(len(cond.dev))}
    A["integrity"] = integ

    # ---- divisão e vazamento
    all_folds = folds_for(cond, k, r, p["seed"])
    A["split"] = au.split_audit(cond.y, cond.groups, cond.dev, cond.test, all_folds)
    dev_b, test_b = blocks(d["sig"]) | blocks(d["bkg"]), blocks(d.get("test_sig")) | blocks(d.get("test_bkg"))
    A["split"]["generation_blocks"] = {"dev": sorted(f"{s}_{n:04d}" for s, n in dev_b),
                                       "test": sorted(f"{s}_{n:04d}" for s, n in test_b),
                                       "shared": sorted(f"{s}_{n:04d}" for s, n in dev_b & test_b)}
    nd = au.near_duplicates(cond.X[cond.dev], cond.groups[cond.dev], cond.X[cond.test], cfg["vizinhos"]["k"])
    arrays.update(d_test=nd.pop("d_test"), d_dev=nd.pop("d_dev"))
    A["near_duplicates"] = nd

    # ---- distribuições e cinemática: só desenvolvimento
    dd = eda.dev_data(cond)
    dv = cond.dev
    dist = au.distributions(dd.raw, dd.X, dd.y)
    A["kinematics"] = au.kinematics(cond.ds.et[dv], cond.ds.eta[dv], cond.ds.avgmu[dv], dd.y)
    t_audit = time.time() - t1
    stop = (A["integrity"]["n_nonfinite"] or A["integrity"]["duplicates_rings"]["dev_test_shared_sets"]
            or A["integrity"]["duplicates_normalized"]["dev_test_shared_sets"] or A["split"]["dev_test_shared_events"]
            or A["split"]["max_shared_events_in_folds"] or A["split"]["generation_blocks"]["shared"] or short
            or any(a["repeated_file_event_pos"] for a in A["selection"].values()))
    A["stop_rule_triggered"] = bool(stop)
    log(f"[{name}] auditoria: {t_audit:.0f} s; regra de parada: {'DISPARADA' if stop else 'não disparada'}")

    out = Path(out_root) / name
    out.mkdir(parents=True, exist_ok=True)
    for a in ("raw", "norm"):
        for cls in eda.CLASSES:
            for s, v in dist[a][cls].items():
                arrays[f"{a}_{cls}_{s}"] = v
    arrays.update(eig_norm=dist["redundancy"]["spectrum_norm"].pop("eigvals"),
                  eig_z=dist["redundancy"]["spectrum_z"].pop("eigvals"),
                  et_dev=cond.ds.et[dv], eta_dev=cond.ds.eta[dv], y_dev=dd.y)
    A["distributions"] = {"std_ratio_max_min": {a: dist[a]["std_ratio_max_min"] for a in ("raw", "norm")},
                          "summary": {a: {cls: summarize_moments(dist[a][cls]) for cls in eda.CLASSES}
                                      for a in ("raw", "norm")},
                          "redundancy": dist["redundancy"]}
    np.savez_compressed(out / "auditoria.npz", **arrays)
    (out / "auditoria.json").write_text(json.dumps(_jsonable(A), indent=2, ensure_ascii=False))
    if stop and not subsample:
        log(f"[{name}] REGRA DE PARADA: relatório gravado em {out}; referências não ajustadas")
        return False
    if audit_only:                                   # --so-auditoria: refaz só a parte A, sem tocar nos ajustes
        return True

    # ---- B. referências: ajuste e escolha só no desenvolvimento; teste só em evaluate_fold
    te = cond.test
    _G.update(X=dd.X, y=dd.y, folds=all_folds, cfg=cfg, seed=p["seed"], k=k, X_test=cond.X[te], y_test=cond.y[te])
    t1 = time.time()
    rows, t_folds = {}, {}
    with mp.get_context("fork").Pool(workers) as pool:
        for j, row, t_fit in pool.imap_unordered(_fold_task, range(len(all_folds))):
            rows[j], t_folds[j] = row, t_fit
            log(f"[{name}] fold {j + 1}/{len(all_folds)} ({t_fit:.0f} s): " +
                ", ".join(f"{m} SP {100 * rr['sp_test_max']:.2f}" for m, rr in row.items()) +
                f"; hgb {rows[j]['hgb']['params']}")
    t_fit = time.time() - t1
    res = {m: {"name": m, "model": m, "combo": "", "folds": [rows[j][m] for j in sorted(rows)]} for m in rows[0]}
    wcfg = {"data": d, "config_path": ccfg["config_path"],
            "protocol": {"folds": k, "final_repeats": r, "final_inits": 1, "max_epochs": None, "patience": None}}
    grid.write_final(out, cond, res, wcfg, {"rule": "referência (dummy, gradient boosting)"},
                     extra_config={"auditoria_config": "configs/auditoria.toml", "subsample": subsample})
    choices = [{key: f[key] for key in ("fold", "params", "sp_val_by_params", "seconds_fit")}
               for f in res["hgb"]["folds"]]
    (out / "escolhas.json").write_text(json.dumps(_jsonable(choices), indent=2, ensure_ascii=False))
    timing = {"env": grid.environment(workers), "load_s": t_load, "audit_s": t_audit, "fit_wall_s": t_fit,
              "fit_s_by_fold": t_folds, "total_s": time.time() - t0, "folds": k, "repeats": r,
              "subsample": subsample, "n_dev": int(len(cond.dev)), "n_test": int(len(te))}
    (out / "timing.json").write_text(json.dumps(_jsonable(timing), indent=2, ensure_ascii=False))
    for m, rr in res.items():
        v = np.array([f["sp_test_max"] for f in rr["folds"]])
        log(f"[{name}] {NAMES[m]}: SP máx teste {100 * v.mean():.2f} ± {100 * v.std(ddof=1):.2f}")
    log(f"[{name}] total {timing['total_s']:.0f} s → {out}")
    return True


def summarize_moments(s):
    sk = s["skew"][np.isfinite(s["skew"])]
    ku = s["kurtosis"][np.isfinite(s["kurtosis"])]
    return {"skew_median_abs": float(np.median(np.abs(sk))), "skew_min": float(sk.min()), "skew_max": float(sk.max()),
            "n_rings_abs_skew_gt_2": int((np.abs(sk) > 2).sum()), "kurtosis_median": float(np.median(ku)),
            "kurtosis_max": float(ku.max()), "frac_negative": float(s["frac_negative"].mean()),
            "frac_zero": float(s["frac_zero"].mean())}


def cmd_rodar(a, cfg):
    for name in a.only or cfg["conditions"]:
        if not run_condition(name, cfg, a.out, a.subsample, a.folds, a.repeats, a.workers, audit_only=a.so_auditoria):
            sys.exit(2)


# ================================================================================================ analisar
def sources(cfg, root):
    c = cfg["comparisons"]
    return {"dummy_prior": (root, "dummy_prior"), "dummy_stratified": (root, "dummy_stratified"),
            "cut_reta": (c["eda"], "cut_reta"), "logreg": (c["eda"], "logreg"), "hgb": (root, "hgb"),
            "baseline_fixa": (c["fixed"], "baseline"), "baseline_ajustado": (c["tuned"], "baseline"),
            "baseline_bn_ajustado": (c["tuned"], "baseline_bn"), "deep_reg_fixa": (c["fixed"], "deep_reg"),
            "deep_reg_ajustada": (c["tuned"], "deep_reg")}


# Holm sobre as 3 comparações do gradient boosting; as demais, contexto (IC e p sem ajuste).
PAIRS = [("hgb", "logreg"), ("hgb", "baseline_ajustado"), ("deep_reg_ajustada", "hgb")]
CONTEXT = [("logreg", "dummy_stratified"), ("baseline_bn_ajustado", "hgb"), ("deep_reg_fixa", "hgb")]


def cmd_analisar(a, cfg):
    root = Path(a.out)
    out = root / "analise"
    out.mkdir(parents=True, exist_ok=True)
    conds = [c for c in (a.only or cfg["conditions"]) if (root / c / "auditoria.json").exists()]
    A = {c: json.loads((root / c / "auditoria.json").read_text()) for c in conds}
    Z = {c: np.load(root / c / "auditoria.npz") for c in conds}
    subsampled = any(json.loads((root / c / "config.json").read_text()).get("subsample") for c in conds
                     if (root / c / "config.json").exists())
    md = ["# Auditoria dos dados e referências dummy e gradient boosting", "",
          "Registro, seção 21. Integridade, divisão e quase-duplicatas olham o teste (exceção rotulada: sem notas de "
          "modelo, sem escolher nada). Distribuições e cinemática: só o desenvolvimento. Referências: ajuste e escolha "
          "só no desenvolvimento; teste só na avaliação final.", ""]
    md += t_selection(A, conds) + t_integrity(A, conds) + t_zeros(A, conds) + t_split(A, conds)
    md += t_distributions(A, conds) + t_kinematics(A, conds)
    rows, md_m = t_models(cfg, conds, root)
    md += md_m
    if not subsampled:
        md_c, comp, ci_rows = comparisons(cfg, conds, root, PAIRS, CONTEXT, sources(cfg, root))
        md += md_c
        ar.write_csv(out / "comparacoes.csv", comp)
        ar.write_csv(out / "ic_modelos.csv", ci_rows)
        md += t_all_models(cfg, conds, root, out)
    md += t_choices(conds, root)
    fig_distribuicoes(Z, conds, out)
    fig_zeros(A, conds, out)
    fig_cinematica(Z, conds, out)
    fig_vizinhos(Z, conds, out)
    (out / "auditoria.md").write_text("\n".join(md) + "\n")
    ar.write_csv(out / "tabela_referencias.csv", rows)
    print("\n".join(md))
    print(f"→ {out}/auditoria.md")


def t_selection(A, conds):
    md = ["## A. Integridade", "", "### Leitura e seleção (NTUPLEs lidos antes de completar os anéis com zeros)", "",
          "| Condição | Amostra | Lidos | Eventos | Comprimento dos anéis (nº de clusters) | Removidos E_T < 15 | "
          "Removidos \\|η\\| ≥ 2,47 | Não finitos | Mantidos | Mantidos com < 100 anéis | (arquivo, EventNumber, "
          "posição) repetidos |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for c in conds:
        for s, a in A[c]["selection"].items():
            lens = ", ".join(f"{k}: {v}" for k, v in a["ring_len_counts"].items())
            md.append(f"| {CONDITIONS[c]} | {s} | {a['n_read']} | {a['n_events']} | {lens} | {a['removed_et']} | "
                      f"{a['removed_eta']} | {a['removed_nonfinite']} | {a['n_kept']} | {a['kept_ring_len_not_100']} | "
                      f"{a['repeated_file_event_pos']} |")
    lim = [(a["max_abs_eta_100_rings"], a["min_abs_eta_short_rings"]) for c in conds for a in A[c]["selection"].values()]
    md += ["", f"Maior \\|η\\| com 100 anéis: {max(x for x, _ in lim):.3f}; menor \\|η\\| com menos de 100: "
           f"{min(y for _, y in lim if y is not None):.3f}.", ""]
    return md


def t_integrity(A, conds):
    md = ["### Depois da seleção: tipos, valores, duplicatas", "",
          "| Condição | N | Tipos (anéis / E_T / η / rótulo / evento / entrada) | NaN ou ±∞ | Anéis todos zero | "
          "Sentinelas −999 / −9999 / 9999 | Valores mais repetidos nos anéis | Anéis < 0 | Σ\\|r\\| (GeV): mín / 1 % / "
          "mediana / 99 % / máx | Clusters por evento |", "|---|---|---|---|---|---|---|---|---|---|"]
    for c in conds:
        i = A[c]["integrity"]
        t = i["dtypes"]
        ev = ", ".join(f"{x['value']:.3g} ({x['count']}×)" for x in i["excess_values_rings"])
        s = i["sum_abs_gev"]
        md.append(f"| {CONDITIONS[c]} | {i['n']} | {t['rings']} / {t['et']} / {t['eta']} / {t['label']} / {t['group']} / "
                  f"{t['X']} | {i['n_nonfinite']} | {i['all_zero_rings']} | "
                  f"{' / '.join(str(v) for v in i['sentinel_counts'].values())} | {ev} | "
                  f"{ar.pct(i['frac_negative_rings'], 1)} % | {s['min']:.1f} / {s['q01']:.1f} / {s['q50']:.1f} / "
                  f"{s['q99']:.1f} / {s['max']:.1f} | {', '.join(f'{k}: {v}' for k, v in i['clusters_per_event'].items())} |")
    md += ["", "**Duplicatas exatas** (vetor de anéis inteiro; conjuntos de linhas iguais):", "",
           "| Condição | Versão | Conjuntos | Dentro do dev | Dentro do teste | Dev ∩ teste | Entre eventos | "
           "Rótulo conflitante |", "|---|---|---|---|---|---|---|---|"]
    for c in conds:
        for v, lab in (("duplicates_rings", "brutos (MeV)"), ("duplicates_normalized", "normalizados")):
            x = A[c]["integrity"][v]
            md.append(f"| {CONDITIONS[c]} | {lab} | {x['duplicate_sets']} | {x['within_dev_sets']} | "
                      f"{x['within_test_sets']} | {x['dev_test_shared_sets']} | {x['cross_event_sets']} | "
                      f"{x['conflicting_label_sets']} |")
    md += ["", "**Cardinalidade** (desenvolvimento): anéis constantes e nº de valores distintos por anel.", "",
           "| Condição | Anéis constantes | Valores distintos: mín / mediana / máx |", "|---|---|---|"]
    for c in conds:
        u = A[c]["integrity"]["n_unique_dev_summary"]
        md.append(f"| {CONDITIONS[c]} | {len(A[c]['integrity']['constant_rings_dev'])} | "
                  f"{u['min']} / {u['median']:.0f} / {u['max']} (de {u['n_dev']} clusters) |")
    md += ["", "Shower shapes (só nos cortes de referência da análise exploratória):", "",
           "| Condição | Variável | Tipo | mín | 1 % | 99 % | máx | < 0 | > 1 |", "|---|---|---|---|---|---|---|---|---|"]
    for c in conds:
        for v, s in A[c]["integrity"]["shower_shapes"].items():
            md.append(f"| {CONDITIONS[c]} | {v} | {s['dtype']} | {s['min']:.3g} | {s['q01']:.3g} | {s['q99']:.3g} | "
                      f"{s['max']:.3g} | {s['n_negative']} | {s['n_above_1']} |")
    return md + [""]


def t_zeros(A, conds):
    md = ["### De onde vem cada zero (mesmos clusters, anéis sem corte × com corte 2σ)", "",
          "Fração das entradas: **geometria** = zero já sem corte (anel sem célula); **corte 2σ** = não zero sem corte "
          "e zero com corte; **preenchimento** = posições completadas até 100 (clusters com < 100 anéis mantidos).", "",
          "| Condição | Classe | PS | EM1 | EM2 | EM3 | HAD1 | HAD2 | HAD3 | Todas | Preenchimento |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    seen = set()
    for c in conds:
        key = c.replace("_l0", "")
        if key in seen:
            continue
        seen.add(key)
        z = A[c]["zero_origin"]
        for cls, lab in (("eletrons", "elétrons"), ("jatos", "jatos")):
            cells = [f"{ar.pct(z[cls][L]['geometria'], 1)} + {ar.pct(z[cls][L]['corte_2sigma'], 1)}"
                     for L in [n for n, _ in eda.LAYERS] + ["todas"]]
            md.append(f"| {'µ = 0' if key == 'mu0' else 'µ = 250 → 300'} | {lab} | " + " | ".join(cells) +
                      f" | {z['padding_clusters']} clusters |")
    md += ["", "(Cada célula: % geometria + % corte 2σ. Conferência, entradas que são zero sem corte e não zero com "
           "corte (esperado: 0): " + "; ".join(f"{CONDITIONS[c].split(',')[0]}: {A[c]['zero_origin']['l0_nonzero_where_std_zero']}"
                                               f" de {A[c]['zero_origin'].get('n_entries', '?')}"
                                               for c in conds if not c.endswith('_l0')) + ".)", ""]
    return md


def t_split(A, conds):
    md = ["## Divisão e vazamento", "",
          "| Condição | Eventos dev / teste | Eventos dev ∩ teste | Máx. eventos treino ∩ validação (15 folds) | "
          "Fração de sinal: dev / teste / validação (faixa) | Blocos de geração dev ∩ teste |", "|---|---|---|---|---|---|"]
    for c in conds:
        s = A[c]["split"]
        lo, hi = s["sig_frac_val_range"]
        gb = s["generation_blocks"]
        blk = (", ".join(gb["shared"]) or "nenhum") if gb["test"] else "— (teste = 1/5 dos eventos)"
        md.append(f"| {CONDITIONS[c]} | {s['n_events_dev']} / {s['n_events_test']} | {s['dev_test_shared_events']} | "
                  f"{s['max_shared_events_in_folds']} | {ar.pct(s['sig_frac_dev'], 1)} / {ar.pct(s['sig_frac_test'], 1)} "
                  f"/ {ar.pct(lo, 1)}–{ar.pct(hi, 1)} % | {blk} |")
    md += ["", "**Quase-duplicatas** (distância euclidiana nos anéis normalizados ao vizinho mais próximo; dev → dev "
           "procura o vizinho de **outro** evento):", "",
           "| Condição | teste → dev: 1 % / 5 % / mediana | dev → dev: 1 % / 5 % / mediana | Teste abaixo do 1 % do dev | "
           "Distância zero |", "|---|---|---|---|---|"]
    for c in conds:
        n = A[c]["near_duplicates"]
        a_, b = n["test_to_dev"], n["dev_to_dev_other_event"]
        md.append(f"| {CONDITIONS[c]} | {a_['0.01']:.4f} / {a_['0.05']:.4f} / {a_['0.5']:.4f} | {b['0.01']:.4f} / "
                  f"{b['0.05']:.4f} / {b['0.5']:.4f} | {ar.pct(n['test_frac_below_dev_q01'], 1)} % | "
                  f"{n['n_test_exact_zero']} |")
    return md + [""]


def t_distributions(A, conds):
    md = ["## Distribuições, escalas e assimetria por anel (desenvolvimento)", "",
          "| Condição | Anéis | Classe | Assimetria g₁: mediana \\|g₁\\| / mín / máx | Anéis com \\|g₁\\| > 2 | Curtose "
          "(excesso): mediana / máx | Fração < 0 | Fração zero |", "|---|---|---|---|---|---|---|---|"]
    for c in conds:
        for a, lab in (("raw", "brutos"), ("norm", "normalizados")):
            for cls, cl in (("todos", "todos"), ("eletrons", "elétrons"), ("jatos", "jatos")):
                s = A[c]["distributions"]["summary"][a][cls]
                md.append(f"| {CONDITIONS[c]} | {lab} | {cl} | {s['skew_median_abs']:.1f} / {s['skew_min']:.1f} / "
                          f"{s['skew_max']:.1f} | {s['n_rings_abs_skew_gt_2']} | {s['kurtosis_median']:.0f} / "
                          f"{s['kurtosis_max']:.0f} | {ar.pct(s['frac_negative'], 1)} % | {ar.pct(s['frac_zero'], 1)} % |")
    md += ["", "| Condição | Desvio por anel, maior / menor: brutos / normalizados | Autovalores ~0 (normalizados / "
           "z-score) | Nº de condição (normalizados / z-score) | Pares \\|r\\| > 0,9 / 0,95 | VIF máx / mediana |",
           "|---|---|---|---|---|---|"]
    for c in conds:
        d = A[c]["distributions"]
        r = d["redundancy"]
        sr = d["std_ratio_max_min"]
        md.append(f"| {CONDITIONS[c]} | {sr['raw']:.3g} / {sr['norm']:.3g} | {r['spectrum_norm']['n_near_zero']} / "
                  f"{r['spectrum_z']['n_near_zero']} | {r['spectrum_norm']['condition_number']:.3g} / "
                  f"{r['spectrum_z']['condition_number']:.3g} | {r['pairs_abs_r_gt_0.9']} / {r['pairs_abs_r_gt_0.95']} | "
                  f"{r['vif_max']:.3g} / {r['vif_median']:.3g} |")
    return md + [""]


def t_kinematics(A, conds):
    md = ["## E_T, η e µ por classe (desenvolvimento, descritivo)", "",
          "| Condição | Variável | Elétrons: 10 / 50 / 90 % | Jatos: 10 / 50 / 90 % | KS | AUC da variável sozinha |",
          "|---|---|---|---|---|---|"]
    lab = {"et": "E_T (GeV)", "abs_eta": "\\|η\\|", "avgmu": "µ"}
    for c in conds:
        if c.endswith("_l0"):
            continue                                            # mesmos clusters da versão sem corte
        for v, s in A[c]["kinematics"].items():
            md.append(f"| {CONDITIONS[c].split(',')[0]} | {lab[v]} | {' / '.join(f'{x:.2f}' for x in s['q_sig'])} | "
                      f"{' / '.join(f'{x:.2f}' for x in s['q_bkg'])} | {s['ks']:.3f} | {s['auc']:.3f} |")
    return md + [""]


def _final(path, cond, key):
    f = Path(path) / cond / "final.json"
    return json.loads(f.read_text()).get(key) if f.exists() else None


def model_row(cond, m, label, src, key, f):
    sp = np.array([x["sp_test_max"] for x in f])
    get = lambda k1, k2: float(np.mean([x["test"][k1][k2] for x in f]))  # noqa: E731
    return {"cond": cond, "model": m, "label": label, "source": str(src), "n_models": len(f),
            "sp_test_max": sp.mean(), "sp_sd": sp.std(ddof=1),
            "auc_test": float(np.mean([x["auc_test"] for x in f])) if "auc_test" in f[0] else np.nan,
            "sp_at_val_thr": (float(np.mean([x["test_at_val_sp_thr"]["sp"] for x in f]))
                              if "test_at_val_sp_thr" in f[0] else np.nan),
            **{f"{op}_{q}": get(op, q) for op in ("tight", "medium", "loose") for q in ("pd", "pf")}}


def t_models(cfg, conds, root):
    md = ["## B. Referências que faltavam (15 modelos, mesmo teste)", "",
          "SP máximo de teste (média ± desvio entre os 15 modelos); AUC de teste; P_D / P_F no Tight com o limiar da "
          "validação; SP no limiar de SP máximo **da validação**; piso analítico do dummy.", "",
          "| Condição | Modelo | SP máx teste | AUC | Tight P_D / P_F | SP no limiar da validação | Piso analítico |",
          "|---|---|---|---|---|---|---|"]
    rows = []
    for c in conds:
        for m in ("dummy_prior", "dummy_stratified", "hgb"):
            f = _final(root, c, m)
            if f is None:
                continue
            r = model_row(c, m, NAMES[m], root, m, f)
            rows.append(r)
            prior = np.mean([x["prior_train"] for x in f])
            floor = au.sp_dummy_floor(prior)
            fl = {"dummy_prior": ar.pct(floor["prior"]), "dummy_stratified": ar.pct(floor["stratified"])}.get(m, "—")
            md.append(f"| {CONDITIONS[c]} | {NAMES[m]} | {ar.pct(r['sp_test_max'])} ± {ar.pct(r['sp_sd'])} | "
                      f"{r['auc_test']:.3f} | {ar.pct(r['tight_pd'], 1)} / {ar.pct(r['tight_pf'], 1)} | "
                      f"{ar.pct(r['sp_at_val_thr'])} | {fl} |")
    return rows, md + [""]


def t_all_models(cfg, conds, root, out):
    """A tabela de todos os modelos da análise exploratória (tabela_modelos.csv, sem sobrescrever) mais dummy e gradient boosting e,
    se já existir, o protocolo da tese."""
    eda_tab = Path(cfg["comparisons"]["eda_table"])
    rows = [r for r in csv.DictReader(open(eda_tab)) if r["cond"] in conds]
    for c in conds:
        for m in ("dummy_prior", "dummy_stratified", "hgb"):
            f = _final(root, c, m)
            if f:
                r = model_row(c, m, NAMES[m], root, m, f)
                rows.append({"cond": c, "model": NAMES[m], "key": m, "source": str(root), "sp_test_max": r["sp_test_max"],
                             "sp_sd": r["sp_sd"], "n_models": r["n_models"],
                             **{f"{op}_{q}": r[f"{op}_{q}"] for op in ("tight", "medium", "loose") for q in ("pd", "pf")}})
        tese = Path(cfg["tese"]["root"])
        for key in ("baseline", "baseline_bn", "deep_reg"):
            f = _final(tese, c, key)
            if f:
                r = model_row(c, key, NAMES[f"{key}_tese"], tese, key, f)
                rows.append({"cond": c, "model": NAMES[f"{key}_tese"], "key": key, "source": str(tese),
                             "sp_test_max": r["sp_test_max"], "sp_sd": r["sp_sd"], "n_models": r["n_models"],
                             **{f"{op}_{q}": r[f"{op}_{q}"] for op in ("tight", "medium", "loose") for q in ("pd", "pf")}})
    ar.write_csv(out / "tabela_modelos_auditoria.csv", rows)
    return ["Tabela de todos os modelos (a da análise exploratória mais dummy, gradient boosting e, se houver, o protocolo da tese): "
            "`tabela_modelos_auditoria.csv`.", ""]


def comparisons(cfg, conds, root, pairs, context, src, title="Comparações pareadas (SP máximo de teste)"):
    c = cfg["comparisons"]
    md = [f"## {title}", "",
          f"Δ = A − B, pareado modelo a modelo (mesmos 15 folds) e evento a evento. t pareado com a correção de "
          f"Nadeau–Bengio (J = 15, ρ = {c['rho']}; heurística aqui) e bootstrap por evento (B = {c['boot']}); "
          f"Holm sobre as {len(pairs)} primeiras comparações de cada condição; as de contexto têm p sem ajuste.", "",
          "| Condição | Comparação | Δ (pontos) | ± (modelos) | Δ > 0 | IC 95 % (bootstrap) | p t corrigido | "
          "p bootstrap |", "|---|---|---|---|---|---|---|---|"]
    rows, ci_rows = [], []
    for cond in conds:
        runs = {s: ar.Run(Path(s) / cond) for s in {s for s, _ in src.values()}}
        base = next(iter(runs.values()))
        for r in runs.values():
            assert np.array_equal(r.z["test_idx"], base.z["test_idx"]) and np.array_equal(r.y, base.y), \
                f"{cond}: teste de {r.path} difere"
        n = min(r.n for r in runs.values())
        scores = {m: runs[s].scores(key, n) for m, (s, key) in src.items()}
        thr = {m: runs[s].thresholds(key, n) for m, (s, key) in src.items()}
        t0 = time.time()
        point, boot = stats.bootstrap_draws(scores, base.y, base.events(), c["boot"], c["boot_seed"], thr)
        print(f"bootstrap {cond}: {time.time() - t0:.0f} s", flush=True)
        for row in stats.summarize_models(point, boot):
            if row["metric"] in ("sp_max", "auc", "pf_tight", "pd_tight"):
                ci_rows.append({"cond": cond, **row})
        fam = []
        for A_, B_ in pairs + context:
            ct = stats.contrast(point, boot, {A_: 1, B_: -1}, "sp_max")
            t, p_t, _ = stats.corrected_ttest(ct.pop("d_folds"), c["rho"])
            fam.append({"cond": cond, "A": A_, "B": B_, "p_t": p_t, "t": t, "family": "holm" if (A_, B_) in pairs
                        else "contexto", **ct})
        main = [r_ for r_ in fam if r_["family"] == "holm"]
        for key in ("p_t", "p_boot"):
            for r_, adj in zip(main, stats.holm([r_[key] for r_ in main])):
                r_[key + "_holm"] = adj
        for r_ in fam:
            ph = (f"{ar.pfmt(r_['p_t_holm'])} (Holm) | {ar.pfmt(r_['p_boot_holm'])} (Holm)" if "p_t_holm" in r_
                  else f"{ar.pfmt(r_['p_t'])} | {ar.pfmt(r_['p_boot'])}")
            md.append(f"| {CONDITIONS[cond]} | {NAMES[r_['A']]} − {NAMES[r_['B']]} | {ar.spct(r_['delta'])} | "
                      f"{ar.pct(r_['sd_folds'])} | {r_['folds_pos']}/{r_['n_models']} | [{ar.spct(r_['ci_lo'])}; "
                      f"{ar.spct(r_['ci_hi'])}] | {ph} |")
        rows += fam
    return md + [""], rows, ci_rows


def t_choices(conds, root):
    md = ["## Gradient boosting: escolha por fold (validação) e tempo", "",
          "| Condição | Combinação escolhida: nº de folds | Tempo de ajuste da grade por fold (s): mín / mediana / máx |",
          "|---|---|---|"]
    for c in conds:
        f = root / c / "escolhas.json"
        if not f.exists():
            continue
        ch = json.loads(f.read_text())
        combos = {}
        for x in ch:
            key = f"{x['params']['max_leaf_nodes']} folhas, lr {x['params']['learning_rate']}, {x['params']['max_iter']} it."
            combos[key] = combos.get(key, 0) + 1
        t = [x["seconds_fit"] for x in ch]
        md.append(f"| {CONDITIONS[c]} | {'; '.join(f'{k}: {v}' for k, v in sorted(combos.items()))} | "
                  f"{min(t):.0f} / {np.median(t):.0f} / {max(t):.0f} |")
    return md + [""]


# ================================================================================================ figuras
def _layers(ax):
    for e in eda.layer_edges()[1:-1]:
        ax.axvline(e - 0.5, color=ar.GRID, lw=0.8, zorder=0)


def _layer_ticks(ax):
    e = eda.layer_edges()
    mids = list((e[:4] + e[1:5]) / 2 - 0.5) + [(e[4] + e[7]) / 2 - 0.5]      # HAD1–3 juntas: são só 12 anéis
    ax.set_xticks(mids, [n for n, _ in eda.LAYERS[:4]] + ["HAD1–3"])


def fig_distribuicoes(Z, conds, out):
    plt = ar.plot_setup()
    pick = [c for c in conds if not c.endswith("_l0")] + [c for c in conds if c.endswith("_l0")]
    fig, axes = plt.subplots(3, 1, figsize=(13, 10), sharex=True)
    x = np.arange(100)
    for i, c in enumerate(pick):
        z = Z[c]
        kw = dict(color=ar.COLORS[i % 4], marker=ar.MARKERS[i % 4], ms=3, lw=0.8, label=CONDITIONS[c])
        axes[0].plot(x, z["raw_todos_skew"], **kw)
        axes[1].plot(x, z["norm_todos_skew"], **kw)
        axes[2].plot(x, z["norm_todos_std"], **kw)
    axes[0].set_ylabel("assimetria g₁\n(anéis brutos, MeV)")
    axes[1].set_ylabel("assimetria g₁\n(normalizados)")
    axes[2].set_ylabel("desvio-padrão\n(normalizados, log)")
    axes[2].set_yscale("log")
    for ax in axes:
        _layers(ax)
        ax.axhline(0, color=ar.MUTED, lw=0.6)
    _layer_ticks(axes[2])
    axes[2].set_xlabel("anel (camadas separadas pelas linhas)")
    axes[0].legend(ncol=4, loc="upper left", fontsize=9)
    ratios = [np.nanmax(Z[c]["norm_todos_std"]) / np.nanmin(Z[c]["norm_todos_std"][Z[c]["norm_todos_std"] > 0])
              for c in pick]
    fig.suptitle(f"Anéis muito assimétricos e com desvios que variam {min(ratios):.0f}× a {max(ratios):.0f}× entre anéis: "
                 "o mau condicionamento da ablação está nos dados", x=0.01, ha="left", color=ar.MUTED)
    fig.tight_layout()
    fig.savefig(out / "fig_distribuicoes.png", dpi=110)
    plt.close(fig)


def fig_zeros(A, conds, out):
    plt = ar.plot_setup()
    pick = [c for c in conds if not c.endswith("_l0")] or conds
    layers = [n for n, _ in eda.LAYERS]
    fig, axes = plt.subplots(1, len(pick), figsize=(6.5 * len(pick), 4.2), squeeze=False, sharey=True)
    for j, c in enumerate(pick):
        ax = axes[0, j]
        z = A[c]["zero_origin"]
        w = 0.38
        for k, (cls, lab, col) in enumerate((("eletrons", "elétrons", ar.COLORS[0]), ("jatos", "jatos", ar.COLORS[1]))):
            geo = np.array([100 * z[cls][L]["geometria"] for L in layers])
            cut = np.array([100 * z[cls][L]["corte_2sigma"] for L in layers])
            xs = np.arange(len(layers)) + (k - 0.5) * w
            ax.bar(xs, geo, w, color=col, label=f"{lab}: geometria (sem célula)")
            ax.bar(xs, cut, w, bottom=geo, color=col, alpha=0.4, label=f"{lab}: corte 2σ (abaixo do ruído)")
        ax.set_xticks(range(len(layers)), layers)
        ax.set_ylabel("% das entradas que são zero")
        ax.set_title(CONDITIONS[c].split(",")[0] + " (preenchimento: 0 entradas)", loc="left", fontsize=10)
    axes[0, 0].legend(fontsize=8, loc="upper left")
    fig.suptitle("De onde vem cada zero: geometria (sem corte) e energia abaixo do ruído (corte 2σ); nenhum de "
                 "preenchimento", x=0.01, ha="left", color=ar.MUTED)
    fig.tight_layout()
    fig.savefig(out / "fig_zeros_origem.png", dpi=110)
    plt.close(fig)


def fig_cinematica(Z, conds, out):
    plt = ar.plot_setup()
    pick = [c for c in conds if not c.endswith("_l0")] or conds[:1]
    fig, axes = plt.subplots(len(pick), 2, figsize=(11, 3.6 * len(pick)), squeeze=False)
    for i, c in enumerate(pick):
        z = Z[c]
        y = z["y_dev"]
        for j, (v, lab, bins) in enumerate(((z["et_dev"], "E_T (GeV)", np.linspace(15, 120, 43)),
                                            (np.abs(z["eta_dev"]), "|η|", np.linspace(0, 2.47, 39)))):
            ax = axes[i, j]
            for cls, col in ((1, ar.COLORS[0]), (0, ar.COLORS[1])):
                ax.hist(v[y == cls], bins=bins, density=True, histtype="step", lw=1.6, color=col,
                        label="elétrons (Z→ee)" if cls else "jatos (JF17)")
            ax.set_xlabel(lab)
            ax.set_ylabel("densidade")
            ax.set_title(CONDITIONS[c].split(",")[0], loc="left", fontsize=10)
        axes[i, 0].legend()
    fig.suptitle("Cinemática por classe (desenvolvimento): E_T difere, |η| quase não", x=0.01, ha="left", color=ar.MUTED)
    fig.tight_layout()
    fig.savefig(out / "fig_cinematica.png", dpi=110)
    plt.close(fig)


def fig_vizinhos(Z, conds, out):
    plt = ar.plot_setup()
    fig, axes = plt.subplots(1, len(conds), figsize=(4.2 * len(conds), 3.8), squeeze=False)
    for j, c in enumerate(conds):
        ax = axes[0, j]
        a, b = Z[c]["d_test"], Z[c]["d_dev"]
        lo = max(min(a[a > 0].min(), b[b > 0].min()), 1e-5)
        bins = np.geomspace(lo, max(a.max(), b.max()), 50)
        ax.hist(b, bins=bins, density=True, histtype="step", lw=1.6, color=ar.COLORS[0], label="dev → dev (outro evento)")
        ax.hist(a, bins=bins, density=True, histtype="step", lw=1.6, color=ar.COLORS[1], label="teste → dev")
        ax.set_xscale("log")
        ax.xaxis.set_minor_formatter(plt.NullFormatter())     # rótulos menores se sobrepunham
        ax.set_xlabel("distância ao vizinho mais próximo")
        ax.set_title(CONDITIONS[c], loc="left", fontsize=10)
    axes[0, 0].legend(fontsize=9)
    fig.suptitle("Quase-duplicatas: o teste não está mais perto do desenvolvimento do que o desenvolvimento de si mesmo",
                 x=0.01, ha="left", color=ar.MUTED, fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "fig_vizinhos.png", dpi=110)
    plt.close(fig)


# ================================================================================================ custo
def cmd_custo(a, cfg):
    """Gradient boosting de cada condição (fold 0, repetição 0), com a combinação escolhida na validação: tamanho e
    tempo de inferência por candidato, 1 thread, no formato do custo de inferência das redes. O ajuste é refeito com max_iter = o escolhido
    (idêntico ao lido por iterações intermediárias; teste test_staged_equals_separate_fit)."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    root = Path(a.out)
    out = root / "analise"
    out.mkdir(parents=True, exist_ok=True)
    p = cfg["protocol"]
    rows = []
    for c in a.only or cfg["conditions"]:
        ch = json.loads((root / c / "escolhas.json").read_text())[0]
        cond = grid.load_condition(grid.load_config(cfg["conditions"][c])["data"])
        dd = eda.dev_data(cond)
        tr, va = grid.make_folds(dd.y, dd.groups, p["folds"], p["seed"])[0]
        m = HistGradientBoostingClassifier(**ch["params"], early_stopping=False, class_weight="balanced",
                                           random_state=p["seed"]).fit(dd.X[tr], dd.y[tr])
        sp_val = metrics.max_sp(m.decision_function(dd.X[va]), dd.y[va])
        assert abs(sp_val - ch["sp_val_by_params"][str(ch["params"])]) < 1e-9, "refeito difere do escolhido"
        size = au.tree_cost(m, m.n_iter_)
        x1 = dd.X[va][:1]
        xb = dd.X[va][:1024]
        t1 = _timeit(lambda: m.decision_function(x1), cfg["custo"]["n_lote1"])
        tb = _timeit(lambda: m.decision_function(xb), cfg["custo"]["n_lote1024"]) / len(xb)
        rows.append({"cond": c, "params": ch["params"], **size, "sklearn_lote1_us": t1, "sklearn_lote1024_us_por_roi": tb})
        print(rows[-1], flush=True)
    mlp = json.loads(Path(cfg["custo"]["mlp"]).read_text())["rows"]
    base = next(r for r in mlp if r["modelo"].startswith("Baseline (100-5-1)"))
    md = ["# Custo de inferência do gradient boosting (formato do custo de inferência das redes)", "",
          f"maquina3, 1 thread (OMP_NUM_THREADS = {os.environ.get('OMP_NUM_THREADS', '?')}); mediana de "
          f"{cfg['custo']['n_lote1']} chamadas (lote 1) e {cfg['custo']['n_lote1024']} (lote 1024). Comparações por "
          "candidato = soma das profundidades das folhas atingidas (média), o análogo das MACs de uma rede.", "",
          "| Condição | Combinação | Árvores | Nós | Folhas | Comparações por candidato | scikit-learn, lote 1 (µs) | "
          "scikit-learn, lote 1024 (µs/RoI) |", "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        pr = r["params"]
        md.append(f"| {CONDITIONS[r['cond']]} | {pr['max_leaf_nodes']} folhas, lr {pr['learning_rate']}, "
                  f"{pr['max_iter']} it. | {r['n_trees']} | {r['nodes']} | {r['leaves']} | "
                  f"{r['comparisons_per_candidate']:.0f} | {r['sklearn_lote1_us']:.0f} | "
                  f"{r['sklearn_lote1024_us_por_roi']:.2f} |")
    md += ["", f"Referência (custo das redes, mesma máquina): Baseline 100-5-1 com {base['macs']} MACs, PyTorch lote 1 "
           f"{base['torch_lote1_us']:.0f} µs, lote 1024 {base['torch_lote1024_us_por_roi']:.2f} µs/RoI; demais redes em "
           f"`{cfg['custo']['mlp']}`.", ""]
    (out / "custo.md").write_text("\n".join(md) + "\n")
    (out / "custo.json").write_text(json.dumps(_jsonable({"env": grid.environment(1), "rows": rows}), indent=2,
                                               ensure_ascii=False))
    print("\n".join(md))


def _timeit(fn, n):
    for _ in range(min(50, n)):
        fn()
    ts = np.empty(n)
    for i in range(n):
        t = time.perf_counter_ns()
        fn()
        ts[i] = time.perf_counter_ns() - t
    return float(np.median(ts)) / 1e3


# ================================================================================================ tese (item C)
TESE_PAIRS = [("baseline_tese", "baseline_fixa"), ("baseline_tese", "baseline_ajustado"),
              ("deep_reg_tese", "baseline_tese")]
TESE_CONTEXT = [("deep_reg_tese", "deep_reg_fixa"), ("baseline_bn_tese", "baseline_bn_fixa"),
                ("baseline_bn_tese", "baseline_tese"), ("deep_reg_tese", "deep_reg_ajustada"),
                ("baseline_tese", "logreg"), ("deep_reg_tese", "hgb")]


def cmd_tese(a, cfg):
    t = cfg["tese"]
    root, c = Path(t["root"]), cfg["comparisons"]
    out = Path(a.out) / "analise"
    out.mkdir(parents=True, exist_ok=True)
    conds = [x for x in (a.only or cfg["conditions"]) if (root / x / "final.json").exists()]
    have = set(json.loads((root / conds[0] / "final.json").read_text()))
    src = {"baseline_tese": (root, "baseline"), "deep_reg_tese": (root, "deep_reg"),
           "baseline_fixa": (c["fixed"], "baseline"), "baseline_ajustado": (c["tuned"], "baseline"),
           "deep_reg_fixa": (c["fixed"], "deep_reg"), "deep_reg_ajustada": (c["tuned"], "deep_reg"),
           "logreg": (c["eda"], "logreg"), "baseline_bn_fixa": (c["fixed"], "baseline_bn"),
           "hgb": (Path(a.out), "hgb")}
    context = [p for p in TESE_CONTEXT if "baseline_bn_tese" not in p or "baseline_bn" in have]
    if "baseline_bn" in have:
        src["baseline_bn_tese"] = (root, "baseline_bn")
    md = ["# O protocolo da tese para o Baseline e a rede principal", "",
          "Até 5000 épocas (paciência = 5000: a tese não informa a paciência), 10 inicializações por fold (fica a de "
          "maior SP de validação), Xavier uniforme; mesmos 3 × 5 folds, sementes e teste da revisão e da análise exploratória.", "",
          "| Condição | Modelo | SP máx teste | Tight P_D / P_F | Melhor época: mín / mediana / máx | "
          "Modelos com melhor época > 300 |", "|---|---|---|---|---|---|"]
    for x in conds:
        fin = json.loads((root / x / "final.json").read_text())
        for key in [k for k in ("baseline", "baseline_bn", "deep_reg") if k in fin]:
            f = fin[key]
            sp = np.array([r["sp_test_max"] for r in f])
            best = np.array([r["inits"][r["init"]]["best_epoch"] for r in f])
            md.append(f"| {CONDITIONS[x]} | {NAMES[key + '_tese']} | {ar.pct(sp.mean())} ± {ar.pct(sp.std(ddof=1))} | "
                      f"{ar.pct(np.mean([r['test']['tight']['pd'] for r in f]), 1)} / "
                      f"{ar.pct(np.mean([r['test']['tight']['pf'] for r in f]), 1)} | {best.min()} / "
                      f"{int(np.median(best))} / {best.max()} | {(best > 300).sum()}/{len(best)} |")
    md += [""]
    md_c, comp, ci_rows = comparisons(cfg, conds, Path(a.out), TESE_PAIRS, context, src,
                                      "Comparações pareadas do protocolo da tese (SP máximo de teste)")
    md += md_c
    curves = Path(t["curves"])
    if curves.exists():
        md += tese_curvas(curves, conds, out)
    (out / "tese.md").write_text("\n".join(md) + "\n")
    ar.write_csv(out / "tese_comparacoes.csv", comp)
    ar.write_csv(out / "tese_ic_modelos.csv", ci_rows)
    print("\n".join(md))


def tese_curvas(root, conds, out):
    plt = ar.plot_setup()
    md = ["## Curvas até 5000 épocas (1 inicialização × 5 folds, repetição 0)", "",
          "| Condição | Modelo | Melhor época de validação (média dos folds) | SP val na época 300 → melhor → 5000 | "
          "Perda val: mínimo (época) → 5000 |", "|---|---|---|---|---|"]
    pick = [x for x in conds if (root / x / "final.json").exists()]
    fig, axes = plt.subplots(1, len(pick), figsize=(4.6 * len(pick), 4), squeeze=False, sharey=False)
    for j, x in enumerate(pick):
        fin = json.loads((root / x / "final.json").read_text())
        ax = axes[0, j]
        for i, key in enumerate([k for k in ("baseline", "baseline_bn", "deep_reg") if k in fin]):
            cv = [r["inits"][0]["curve"] for r in fin[key]]
            sp = np.mean([c_["val_sp"] for c_ in cv], 0)
            loss = np.mean([c_["val_loss"] for c_ in cv], 0)
            b = int(np.argmax(sp)) + 1
            lmin = int(np.argmin(loss)) + 1
            md.append(f"| {CONDITIONS[x]} | {NAMES[key + '_tese']} | {b} | {ar.pct(sp[299])} → {ar.pct(sp.max())} → "
                      f"{ar.pct(sp[-1])} | {loss.min():.3f} ({lmin}) → {loss[-1]:.3f} |")
            ax.plot(np.arange(1, len(sp) + 1), 100 * sp, color=ar.COLORS[i], lw=1.2, label=NAMES[key + "_tese"])
        ax.axvline(300, color=ar.MUTED, lw=0.8, ls="--")
        ax.set_xscale("log")
        ax.set_xlabel("época (log); tracejado: 300 épocas")
        ax.set_ylabel("SP de validação (%)")
        ax.set_title(CONDITIONS[x], loc="left", fontsize=10)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("Protocolo da tese (média de 5 folds): o baseline fica num platô e volta a subir depois de ~200 épocas; a rede profunda chega cedo ao máximo", x=0.01, ha="left",
                 color=ar.MUTED)
    fig.tight_layout()
    fig.savefig(out / "fig_tese_curvas.png", dpi=110)
    plt.close(fig)
    return md + [""]


# ================================================================================================ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("rodar", "analisar", "custo", "tese", "tudo"))
    ap.add_argument("--config", default="configs/auditoria.toml")
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--subsample", type=float)
    ap.add_argument("--folds", type=int)
    ap.add_argument("--repeats", type=int)
    ap.add_argument("--so-auditoria", action="store_true", help="rodar: só a parte A (integridade, divisão, "
                    "distribuições), sem reajustar as referências")
    a = ap.parse_args()
    cfg = load_cfg(a.config)
    if a.cmd in ("rodar", "tudo"):
        cmd_rodar(a, cfg)
    if a.cmd in ("analisar", "tudo"):
        cmd_analisar(a, cfg)
    if a.cmd == "custo":
        cmd_custo(a, cfg)
    if a.cmd == "tese":
        cmd_tese(a, cfg)


if __name__ == "__main__":
    main()
