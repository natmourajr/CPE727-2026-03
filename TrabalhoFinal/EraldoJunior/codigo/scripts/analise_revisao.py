#!/usr/bin/env python
"""Análises da revisão. Não treina nada: lê as pastas de resultados.

  python scripts/analise_revisao.py ic         # IC por bootstrap das rodadas versionadas (artigo e grid rodada 1)
  python scripts/analise_revisao.py empates    # SP com e sem tratamento de empates em paired_test.weighted_max_sp
  python scripts/analise_revisao.py ablacao    # ablação BN × dropout × L2 × profundidade × z-score
  python scripts/analise_revisao.py grid2      # grid search rodada 2 (ajustado × fixo, com CV repetida)
  python scripts/analise_revisao.py rotulos    # poucos rótulos
  python scripts/analise_revisao.py curvas     # curvas de aprendizado
  python scripts/analise_revisao.py eficiencia # P_D e P_F por faixa de E_T e |η| (tese p. 94)
  python scripts/analise_revisao.py tudo

Saídas em results/revisao/analise/<análise>/ (copiar para relatorio/resultados/revisao/).

Convenções:
- "± (folds)" = desvio entre os J modelos (5 folds, ou 3 × 5 com a validação cruzada repetida): variação do treino.
- "IC 95 %" = bootstrap por evento no teste (B = 2000): variação do conjunto de teste, que é o mesmo para todos.
- Testes: t pareado corrigido (Nadeau e Bengio, 2003; Bouckaert e Frank, 2004; rho = n_val/n_treino = 1/4) e
  bootstrap pareado por evento; Holm dentro de cada família (Holm, 1979).
"""
from __future__ import annotations

import csv
import json
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

from tfdl import metrics, stats
from tfdl import plotfmt  # noqa: E402

plotfmt.install()                                    # símbolos em mathtext (P_D, R_had, D_KL…)

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paired_test  # noqa: E402  (test_groups, weighted_max_sp)

OUT = Path("results/revisao/analise")
CONDITIONS = {"mu0": "µ = 0, sem corte", "mu0_l0": "µ = 0, 2σ",
              "mu250_300": "µ = 250 → 300, sem corte", "mu250_300_l0": "µ = 250 → 300, 2σ"}
CUT_PAIRS = {"µ = 0": ("mu0", "mu0_l0"), "µ = 250 → 300": ("mu250_300", "mu250_300_l0")}
RHO = 1 / 4                      # n_val / n_treino no 5-fold interno
B = 2000
SEED = 12345
NAMES = {"baseline": "Baseline", "baseline_bn": "Baseline + BN", "baseline_reg": "Baseline + BN + dropout + L2",
         "baseline_z": "Baseline, entrada z-score", "deep": "DeepNN", "deep_bn": "DeepNN + BN",
         "deep_do": "DeepNN + dropout", "deep_l2": "DeepNN + L2", "deep_bn_do": "DeepNN + BN + dropout",
         "deep_bn_l2": "DeepNN + BN + L2", "deep_do_l2": "DeepNN + dropout + L2",
         "deep_reg": "DeepNN + Regul. (BN + dropout + L2)", "deep_z": "DeepNN, entrada z-score",
         "ae": "AE + Classif.", "ae_ft": "AE + Classif., ajuste fino"}
OPS = ("tight", "medium", "loose")
# paleta do trabalho (scripts/make_figures.py) + amarelo da paleta de referência; sempre com marcador e rótulo
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#f2a600"]
MARKERS = ["o", "s", "D", "^"]
SURFACE, TEXT, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"


def name(m):
    for suf, lab in (("_top", " (maior média)"),):
        if m.endswith(suf):
            return name(m[:-len(suf)]) + lab
    return NAMES.get(m, m)


def pct(x, d=2):
    return f"{100 * x:.{d}f}".replace(".", ",")


def spct(x, d=2):
    return f"{100 * x:+.{d}f}".replace(".", ",")


def pfmt(p):
    return f"{p:.1e}" if p < 0.001 else f"{p:.3f}"


# ------------------------------------------------------------------------------------------------ leitura
class Run:
    """Uma pasta de resultados (run_experiments.py, grid search ou variantes.py)."""

    def __init__(self, path):
        self.path = Path(path)
        self.cfg = json.loads((self.path / "config.json").read_text())
        self.z = np.load(self.path / "scores.npz")
        self.final = json.loads((self.path / "final.json").read_text()) if (self.path / "final.json").exists() else {}
        self.y = self.z["y_test"]
        self.n = int(self.cfg["folds"]) * int(self.cfg.get("repeats", 1))

    def models(self):
        return sorted({k.rsplit("_fold", 1)[0] for k in self.z.files if "_fold" in k})

    def scores(self, m, n=None):
        return [self.z[f"{m}_fold{j}"] for j in range(n or self.n)]

    def thresholds(self, m, n=None):
        if m not in self.final:
            return None
        return [f["thresholds"] for f in self.final[m][:(n or self.n)]]

    def events(self):
        return _events(json.dumps({k: self.cfg[k] for k in ("sig", "bkg", "test_sig", "test_bkg", "rings", "et_min",
                                                           "seed") if k in self.cfg}, sort_keys=True), self.y.tobytes())


@lru_cache(maxsize=None)
def _events(cfg_json, y_bytes):
    groups, y_check, _ = paired_test.test_groups(json.loads(cfg_json))
    assert np.array_equal(np.frombuffer(y_bytes, dtype=y_check.dtype), y_check), "rótulos do teste não batem"
    return stats.event_index(groups)


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def tests_for(rows, family_key="family"):
    """Holm no t corrigido e no bootstrap dentro de cada família (linhas com o mesmo valor de family_key)."""
    fams = {}
    for r in rows:
        fams.setdefault(r[family_key], []).append(r)
    for rs in fams.values():
        for key in ("p_t", "p_boot"):
            for r, adj in zip(rs, stats.holm([r[key] for r in rs])):
                r[key + "_holm"] = float(adj)
    return rows


def contrast_row(point, boot, coefs, metric="sp_max", **extra):
    c = stats.contrast(point, boot, coefs, metric)
    t, p_t, se = stats.corrected_ttest(c.pop("d_folds"), RHO)
    return {**extra, **c, "t": t, "p_t": p_t, "se_t": se}


def table_line(r, label):
    return (f"| {label} | {spct(r['delta'])} | {pct(r['sd_folds'])} | {r['folds_pos']}/{r['n_models']} | "
            f"[{spct(r['ci_lo'])}; {spct(r['ci_hi'])}] | {pfmt(r['p_t_holm'])} | {pfmt(r['p_boot_holm'])} |")


CONTRAST_HEADER = ["| Comparação | Δ (pontos) | ± (folds) | Δ > 0 | IC 95 % (bootstrap) | p t corrigido (Holm) | "
                   "p bootstrap (Holm) |", "|---|---|---|---|---|---|---|"]


def plot_setup():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
                         "font.size": 11, "text.color": TEXT, "axes.labelcolor": MUTED, "xtick.color": MUTED,
                         "ytick.color": MUTED, "axes.edgecolor": GRID, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "axes.axisbelow": True,
                         "legend.frameon": False, "axes.titlesize": 12})
    return plt


# ------------------------------------------------------------------------------------------------ 1. IC
def cmd_ic():
    """Item 2 da revisão: o "±" das tabelas é só a variação do treino. Mede a do teste por bootstrap por evento."""
    out = OUT / "ic"
    models = ["baseline", "deep", "deep_reg", "ae"]
    pairs = [("deep_reg", "baseline"), ("deep", "baseline"), ("ae", "baseline"), ("deep_reg", "deep")]
    md = ["# Incerteza do teste: bootstrap por evento (revisão, item 2)", "",
          "Duas incertezas diferentes. **± (folds)**: desvio entre os 5 modelos (variação do treino), o que as "
          "tabelas do artigo mostram. **EP bootstrap / IC 95 %**: variação devida ao conjunto de teste ser finito "
          f"(reamostragem de eventos inteiros, B = {B}), que o ± não inclui porque os 5 modelos são avaliados no "
          "mesmo teste. **EP binomial** = √(P_F(1 − P_F)/n_jatos), conta de um modelo só, para conferência. "
          "P_F no mesmo P_D: limiar ajustado no próprio teste (diagnóstico, como em `analyze_same_pd.py`).", ""]
    rows_all, pair_all = [], []
    for root, rlabel in (("results", "artigo (configuração fixa)"), ("results/grid", "grid rodada 1 (regra 1 EP)")):
        md += [f"## {rlabel} — `{root}/<condição>`", ""]
        for cond, clabel in CONDITIONS.items():
            run = Run(Path(root) / cond)
            ev = run.events()
            scores = {m: run.scores(m) for m in models}
            thr = {m: run.thresholds(m) for m in models} if run.final else None
            point, boot = stats.bootstrap_draws(scores, run.y, ev, B, SEED, thr)
            mrows = stats.summarize_models(point, boot)
            n_bkg = int((run.y == 0).sum())
            for r in mrows:
                r.update(root=root, cond=cond)
            rows_all += mrows
            for A, Bm in pairs:
                for q in ("sp_max", "auc", "pf_same_pd_tight"):
                    pr = contrast_row(point, boot, {A: 1, Bm: -1}, q, root=root, cond=cond, A=A, B=Bm,
                                      family=f"{root}|{cond}|{q}")
                    pair_all.append(pr)
            get = {(r["model"], r["metric"]): r for r in mrows}
            md += [f"### {clabel} ({len(run.y)} clusters de teste, {n_bkg} jatos, {int(ev.max()) + 1} eventos)", "",
                   "| Modelo | SP máx: média ± (folds) | EP bootstrap | IC 95 % | AUC [IC 95 %] | "
                   "P_F Tight, mesmo P_D [IC 95 %] | EP binomial do P_F | jatos aceitos |",
                   "|---|---|---|---|---|---|---|---|"]
            for m in models:
                s, a, f = get[(m, "sp_max")], get[(m, "auc")], get[(m, "pf_same_pd_tight")]
                md.append(f"| {name(m)} | {pct(s['point'])} ± {pct(s['sd_folds'])} | {pct(s['se_boot'])} | "
                          f"[{pct(s['ci_lo'])}; {pct(s['ci_hi'])}] | {a['point']:.4f} [{a['ci_lo']:.4f}; "
                          f"{a['ci_hi']:.4f}] | {pct(f['point'])} [{pct(f['ci_lo'])}; {pct(f['ci_hi'])}] | "
                          f"{pct(stats.binomial_se(f['point'], n_bkg))} | ≈ {f['point'] * n_bkg:.0f} |")
            if thr:
                md += ["", "Com os limiares da validação (o ponto de operação usável), P_D / P_F no teste, % "
                       "[IC 95 %]:", "", "| Modelo | " + " | ".join(o.capitalize() for o in OPS) + " |",
                       "|---|---|---|---|"]
                for m in models:
                    cells = []
                    for o in OPS:
                        d, f = get[(m, f"pd_{o}")], get[(m, f"pf_{o}")]
                        cells.append(f"{pct(d['point'], 1)} [{pct(d['ci_lo'], 1)}; {pct(d['ci_hi'], 1)}] / "
                                     f"{pct(f['point'])} [{pct(f['ci_lo'])}; {pct(f['ci_hi'])}]")
                    md.append(f"| {name(m)} | " + " | ".join(cells) + " |")
            md.append("")
            print(f"ic {root} {cond} ok", flush=True)
    tests_for(pair_all)
    md += ["## Diferenças pareadas (A − B)", "",
           "Holm dentro de cada (rodada, condição, métrica), sobre as 4 comparações de `paired_test.py`.", "",
           "| Rodada | Condição | Métrica | Comparação | Δ | ± (folds) | Δ > 0 | IC 95 % | p t corr. (Holm) | "
           "p bootstrap (Holm) |", "|---|---|---|---|---|---|---|---|---|---|"]
    for r in pair_all:
        f = (lambda v: f"{v:+.4f}") if r["metric"] == "auc" else spct
        sd = f"{r['sd_folds']:.4f}" if r["metric"] == "auc" else pct(r["sd_folds"])
        md.append(f"| {r['root']} | {CONDITIONS[r['cond']]} | {r['metric']} | {name(r['A'])} − {name(r['B'])} | "
                  f"{f(r['delta'])} | {sd} | {r['folds_pos']}/{r['n_models']} | [{f(r['ci_lo'])}; {f(r['ci_hi'])}] | "
                  f"{pfmt(r['p_t_holm'])} | {pfmt(r['p_boot_holm'])} |")
    # razão entre a incerteza do teste e a do treino
    ratio = [r["se_boot"] / (r["sd_folds"] / np.sqrt(r["n_models"])) for r in rows_all
             if r["metric"] == "sp_max" and r["sd_folds"] > 0]
    md += ["", f"Razão EP do teste (bootstrap) / EP do treino (± folds / √5), SP máximo: mediana "
           f"{np.median(ratio):.1f}, faixa {min(ratio):.1f}–{max(ratio):.1f} ({len(ratio)} casos)."]
    write_csv(out / "ic_modelos.csv", rows_all)
    write_csv(out / "ic_pares.csv", pair_all)
    (out / "ic.md").write_text("\n".join(md) + "\n")
    print(f"→ {out}/ic.md")


# ------------------------------------------------------------------------------------------------ 2. empates
def cmd_empates():
    """Achado menor da revisão: paired_test.weighted_max_sp avalia o SP dentro de grupos de notas empatadas."""
    out = OUT / "empates"
    md = ["# SP máximo com e sem tratamento de empates (revisão, achado menor)", "",
          "`paired_test.weighted_max_sp` percorre os clusters um a um; com notas empatadas, avalia limiares que "
          "separariam clusters de mesma nota (o mesmo defeito corrigido em `metrics.max_sp` na seção 17). "
          "`stats.weighted_roc` agrupa empates. Diferença com pesos 1, por modelo e fold:", "",
          "| Rodada | Condição | Notas repetidas (máx. por modelo) | Maior |ΔSP| (pontos) |", "|---|---|---|---|"]
    rows = []
    for root in ("results", "results/grid"):
        for cond in CONDITIONS:
            run = Run(Path(root) / cond)
            worst, dup = 0.0, 0
            for m in ("baseline", "deep", "deep_reg", "ae"):
                for s in run.scores(m):
                    old = paired_test.weighted_max_sp(np.argsort(-s), run.y, np.ones(len(s)))
                    new = stats.sp_max(*stats.weighted_roc(stats.Ranked(s, run.y), np.ones((1, len(s)))))[0]
                    worst = max(worst, abs(old - new))
                    dup = max(dup, len(s) - len(np.unique(s)))
                    rows.append({"root": root, "cond": cond, "model": m, "old": old, "new": new})
            md.append(f"| {root} | {CONDITIONS[cond]} | {dup} | {100 * worst:.1e} |")
    write_csv(out / "empates.csv", rows)
    (out / "empates.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


# ------------------------------------------------------------------------------------------------ 3. ablação
ABL_CONTRASTS = [
    # (rótulo, coeficientes, família)
    ("Lacuna do artigo: DeepNN + Regul. − Baseline", {"deep_reg": 1, "baseline": -1}, "lacuna"),
    ("Caminho A, 1. normalização: Baseline + BN − Baseline", {"baseline_bn": 1, "baseline": -1}, "caminho A"),
    ("Caminho A, 2. profundidade com BN: DeepNN + BN − Baseline + BN", {"deep_bn": 1, "baseline_bn": -1}, "caminho A"),
    ("Caminho A, 3. dropout + L2 com BN: DeepNN + Regul. − DeepNN + BN", {"deep_reg": 1, "deep_bn": -1}, "caminho A"),
    ("Caminho B, 1. profundidade sem BN: DeepNN − Baseline", {"deep": 1, "baseline": -1}, "caminho B"),
    ("Caminho B, 2. normalização na DeepNN: DeepNN + BN − DeepNN", {"deep_bn": 1, "deep": -1}, "caminho B"),
    ("Caminho B, 3. dropout + L2 com BN: DeepNN + Regul. − DeepNN + BN", {"deep_reg": 1, "deep_bn": -1}, "caminho B"),
    ("Mesma regularização, rasa × profunda: DeepNN + Regul. − Baseline + BN + dropout + L2",
     {"deep_reg": 1, "baseline_reg": -1}, "controles"),
    ("z-score na rasa: Baseline z-score − Baseline", {"baseline_z": 1, "baseline": -1}, "controles"),
    ("BN × z-score na rasa: Baseline + BN − Baseline z-score", {"baseline_bn": 1, "baseline_z": -1}, "controles"),
    ("z-score na profunda: DeepNN z-score − DeepNN", {"deep_z": 1, "deep": -1}, "controles"),
    ("BN × z-score na profunda: DeepNN + BN − DeepNN z-score", {"deep_bn": 1, "deep_z": -1}, "controles"),
]
CUBE = {"deep": (0, 0, 0), "deep_bn": (1, 0, 0), "deep_do": (0, 1, 0), "deep_l2": (0, 0, 1),
        "deep_bn_do": (1, 1, 0), "deep_bn_l2": (1, 0, 1), "deep_do_l2": (0, 1, 1), "deep_reg": (1, 1, 1)}
FACTORS = ("BatchNorm", "dropout 0,3", "L2 1e-4")


def factorial_coefs():
    """Efeitos principais e interações de 2ª ordem do fatorial 2³ (Montgomery, cap. 6): média com − média sem."""
    out = {}
    for i, f in enumerate(FACTORS):
        out[f"efeito principal: {f}"] = {m: (1 if lv[i] else -1) / 4 for m, lv in CUBE.items()}
    for i in range(3):
        for j in range(i + 1, 3):
            out[f"interação: {FACTORS[i]} × {FACTORS[j]}"] = {
                m: (1 if lv[i] == lv[j] else -1) / 4 for m, lv in CUBE.items()}
    return out


def cmd_ablacao(root=Path("results/revisao/ablacao")):
    out = OUT / "ablacao"
    md = ["# Ablação: profundidade, BatchNorm, dropout, L2 e z-score (revisão, item 1)", "",
          "Treino do artigo (lr 1e-3, lote 1024), validação cruzada 3 × 5 (15 modelos por variante, mesmos folds e "
          "sementes para todas), teste de sempre. ± = desvio entre os 15 modelos; IC 95 % = bootstrap por evento "
          f"(B = {B}); p t = t pareado corrigido (J = 15, ρ = 1/4); Holm dentro de cada família.", ""]
    rows, crows, effects, store = [], [], [], {}
    for cond, clabel in CONDITIONS.items():
        run = Run(root / cond)
        ev = run.events()
        ms = [m for m in NAMES if m in run.models()]
        scores = {m: run.scores(m) for m in ms}
        point, boot = stats.bootstrap_draws(scores, run.y, ev, B, SEED, {m: run.thresholds(m) for m in ms})
        store[cond] = (run, point, boot, ev)
        get = {(r["model"], r["metric"]): r for r in stats.summarize_models(point, boot)}
        cfg_v = run.cfg.get("variants", {})
        md += [f"## {clabel}", "", "| Variante | Parâmetros | SP máx val | SP máx teste ± (folds) | IC 95 % | AUC | "
               "P_F Tight (limiar da validação) |", "|---|---|---|---|---|---|---|"]
        from tfdl import grid
        for m in ms:
            v = cfg_v.get(m, {})
            npar = grid.n_params_of(v.get("kind", "mlp"), {k: tuple(x) if isinstance(x, list) else x
                                                         for k, x in v.get("hp", {}).items()})[0] if v else "?"
            sv = np.array([f["sp_val_max"] for f in run.final[m]])
            s, a, pf = get[(m, "sp_max")], get[(m, "auc")], get[(m, "pf_tight")]
            rows.append({"cond": cond, "model": m, "n_params": npar, "sp_val": sv.mean(), "sp_val_sd": sv.std(ddof=1),
                         **{f"{q}_{k}": get[(m, q)][k] for q in ("sp_max", "auc", "pf_tight", "pd_tight")
                            for k in ("point", "sd_folds", "ci_lo", "ci_hi")}})
            md.append(f"| {name(m)} | {npar} | {pct(sv.mean())} ± {pct(sv.std(ddof=1))} | {pct(s['point'])} ± "
                      f"{pct(s['sd_folds'])} | [{pct(s['ci_lo'])}; {pct(s['ci_hi'])}] | {a['point']:.4f} | "
                      f"{pct(pf['point'])} ± {pct(pf['sd_folds'])} |")
        md += ["", "Contrastes no SP máximo de teste:", "", *CONTRAST_HEADER]
        cr = [contrast_row(point, boot, co, cond=cond, label=lab, family=f"{cond}|{fam}") for lab, co, fam in
              ABL_CONTRASTS if all(m in point for m in co)]
        er = [contrast_row(point, boot, co, cond=cond, label=lab, family=f"{cond}|fatorial")
              for lab, co in factorial_coefs().items() if all(m in point for m in co)]
        tests_for(cr)
        tests_for(er)
        gap = cr[0]["delta"]
        for r in cr:
            r["frac_gap"] = r["delta"] / gap if gap else np.nan
            md.append(table_line(r, r["label"]) + (f" ({100 * r['frac_gap']:.0f} % da lacuna)"
                                                    if "caminho" in r["family"] else ""))
        md += ["", "Fatorial 2³ na DeepNN (efeito = média com o fator − média sem, sobre as 4 combinações dos "
               "outros dois; interação = metade da diferença entre o efeito de um fator com e sem o outro):", "",
               *CONTRAST_HEADER]
        md += [table_line(r, r["label"]) for r in er]
        md.append("")
        crows += cr
        effects += er
        print(f"ablação {cond} ok", flush=True)

    # efeito do corte 2σ por variante (mesmos clusters de teste nas duas condições)
    md += ["## Efeito do corte 2σ por variante (2σ − sem corte, SP máximo de teste)", "",
           "Mesmos clusters e eventos nas duas condições de cada µ; pareado por modelo (mesmo fold e semente).", "",
           "| µ | Variante | Δ (pontos) | ± (folds) | Δ > 0 | IC 95 % | p t corrigido (Holm) | p bootstrap (Holm) |",
           "|---|---|---|---|---|---|---|---|"]
    cut_rows = []
    for mu, (a, b) in CUT_PAIRS.items():
        (ra, pa, ba, eva), (rb, pb, bb, evb) = store[a], store[b]
        assert np.array_equal(ra.z["test_idx"], rb.z["test_idx"]) and np.array_equal(eva, evb)
        scores = {f"{m}|{c}": r.scores(m) for m in NAMES if m in pa and m in pb for c, r in (("sem", ra), ("2s", rb))}
        p, bt = stats.bootstrap_draws(scores, ra.y, eva, B, SEED + 1)
        rs = [contrast_row(p, bt, {f"{m}|2s": 1, f"{m}|sem": -1}, mu=mu, model=m, family=mu)
              for m in NAMES if f"{m}|sem" in p]
        tests_for(rs)
        cut_rows += rs
        for r in rs:
            md.append(f"| {mu} | {name(r['model'])} | {spct(r['delta'])} | {pct(r['sd_folds'])} | "
                      f"{r['folds_pos']}/{r['n_models']} | [{spct(r['ci_lo'])}; {spct(r['ci_hi'])}] | "
                      f"{pfmt(r['p_t_holm'])} | {pfmt(r['p_boot_holm'])} |")
    write_csv(out / "ablacao_variantes.csv", rows)
    write_csv(out / "ablacao_contrastes.csv", crows + effects)
    write_csv(out / "ablacao_corte.csv", cut_rows)
    (out / "ablacao.md").write_text("\n".join(md) + "\n")
    fig_ablacao(rows, out / "fig_ablacao.png")
    print(f"→ {out}/ablacao.md")


def fig_ablacao(rows, png):
    plt = plot_setup()
    order = [m for m in NAMES if any(r["model"] == m for r in rows)]
    fig, axes = plt.subplots(1, 4, figsize=(15, 0.42 * len(order) + 1.6), sharey=True)
    for ax, cond in zip(axes, CONDITIONS):
        rs = {r["model"]: r for r in rows if r["cond"] == cond}
        for i, m in enumerate(order):
            r = rs[m]
            fam = 0 if m.startswith("baseline") else 2 if m.startswith("deep") else 1
            x, lo, hi = 100 * r["sp_max_point"], 100 * r["sp_max_ci_lo"], 100 * r["sp_max_ci_hi"]
            sd = 100 * r["sp_max_sd_folds"]
            ax.plot([lo, hi], [i, i], color=COLORS[fam], lw=1.2, alpha=0.45, solid_capstyle="round")
            ax.errorbar([x], [i], xerr=[sd], fmt=MARKERS[fam], color=COLORS[fam], ms=7, mec=SURFACE, mew=1.5,
                        elinewidth=2.2, capsize=0)
        ax.set_title(CONDITIONS[cond], loc="left")
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("SP máximo de teste (%)")
    axes[0].set_yticks(range(len(order)), [name(m) for m in order], color=TEXT)
    axes[0].invert_yaxis()
    fig.suptitle("Ablação — ponto: média de 15 modelos; barra grossa: ± desvio entre modelos (treino); "
                 "barra fina: IC 95 % bootstrap (teste)", x=0.01, ha="left", fontsize=10.5, color=MUTED)
    fig.tight_layout()
    fig.savefig(png, dpi=130)
    plt.close(fig)


# ------------------------------------------------------------------------------------------------ 4. grid rodada 2
def edge_report(best, cfg_models):
    """Por modelo e escolha: eixos em que o valor escolhido é o mínimo ou o máximo da grade."""
    out = {}
    for m, b in best["models"].items():
        g = cfg_models[m]["grid"]
        for which, hp in (("regra", b["hp"]), ("maior média", b["top_hp"])):
            edges = []
            for k, vals in g.items():
                if len(vals) < 2:
                    continue
                key = (lambda v: sum(v)) if isinstance(vals[0], list) else (lambda v: v)
                ks = sorted(key(v) for v in vals)
                v = key(hp[k])
                if v in (ks[0], ks[-1]):
                    edges.append(f"{k}={'mín' if v == ks[0] else 'máx'}")
            out[(m, which)] = edges
    return out


def cmd_grid2(root=Path("results/grid_r2"), r1=Path("results/grid"), fixed=Path("results/revisao/ablacao")):
    from tfdl import grid
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import grid_search
    out = OUT / "grid2"
    out.mkdir(parents=True, exist_ok=True)
    models = ["baseline", "baseline_bn", "deep", "deep_reg", "ae"]
    md = ["# Grid search, rodada 2 (revisão, seção 19.1)", "",
          "Escolha só na validação (fase 1: 5 folds × 1 inicialização; regra do um erro-padrão). Fase 2: 3 × 5 folds "
          "× 3 inicializações. \"Fixa\" = a configuração do artigo retreinada na ablação com os mesmos folds e "
          "sementes (15 modelos), o que permite parear modelo a modelo. Teste de sempre.", ""]
    comp_rows, cut_store = [], {}
    for cond, clabel in CONDITIONS.items():
        cfg = grid.load_config(Path("configs/grid_r2") / f"{cond}.toml")
        best = json.loads((root / cond / "best.json").read_text())
        best1 = json.loads((r1 / cond / "best.json").read_text())
        rows = [{**r, "sp_val_mean": float(r["sp_val_mean"]), "sp_val_sd": float(r["sp_val_sd"]),
                 "n_params": int(r["n_params"]), "n_folds": int(r["n_folds"]), "is_fixed": r["is_fixed"] == "True"}
                for r in csv.DictReader(open(root / cond / "grid.csv"))]
        grid_search.figure(cond, rows, best, out / f"fig_grid2_{cond}.png", models=models, top_n=12,
                           title=f"Grid search, rodada 2 — {clabel}")
        edges = edge_report(best, cfg["models"])
        run, runf = Run(root / cond), Run(fixed / cond)
        assert np.array_equal(run.z["test_idx"], runf.z["test_idx"])
        ev = run.events()
        scores = {}
        for m in models:
            scores[f"{m}:regra"] = run.scores(m)
            if not best["models"][m]["same"]:
                scores[f"{m}:maior média"] = run.scores(m + "_top")
            if m in runf.models():
                scores[f"{m}:fixa"] = runf.scores(m)
        point, boot = stats.bootstrap_draws(scores, run.y, ev, B, SEED)
        cut_store[cond] = (run, scores, ev)
        get = {(r["model"], r["metric"]): r for r in stats.summarize_models(point, boot)}
        md += [f"## {clabel}", "", "| Modelo | Versão | Combinação | Parâm. | SP máx val (fase 1) | SP máx teste ± "
               "(folds) | IC 95 % | Rodada 1 (regra), teste | Bordas |", "|---|---|---|---|---|---|---|---|---|"]
        t1 = grid_search._test_rows(r1 / cond / "table.csv")
        for m in models:
            b = best["models"][m]
            for v, combo, npar, vm, vs in (("regra", b["combo"], b["n_params"], b["sp_val_mean"], b["sp_val_sd"]),
                                           ("maior média", b["top_combo"], b["top_n_params"], b["top_sp_val"],
                                            b["top_sd"]), ("fixa", b["fixed_combo"], None, b["fixed_sp_val_mean"],
                                                           b["fixed_sp_val_sd"])):
                key = f"{m}:{v}"
                if key not in point:
                    continue
                s = get[(key, "sp_max")]
                r1txt = (f"{pct(t1[m]['sp_max'][0])} ({best1['models'][m]['combo']})"
                         if v == "regra" and m in t1 else "")
                md.append(f"| {name(m)} | {v} | `{combo}` | {npar or ''} | {pct(vm)} ± {pct(vs)} | "
                          f"{pct(s['point'])} ± {pct(s['sd_folds'])} | [{pct(s['ci_lo'])}; {pct(s['ci_hi'])}] | "
                          f"{r1txt} | {', '.join(edges.get((m, v), [])) or '—'} |")
        comps = [(f"{m}:regra", f"{m}:fixa") for m in models if f"{m}:fixa" in point]
        comps += [("deep_reg:regra", "baseline:regra"), ("deep_reg:regra", "baseline_bn:regra"),
                  ("baseline_bn:regra", "baseline:regra"), ("deep:regra", "baseline:regra"),
                  ("deep_reg:regra", "deep:regra"), ("ae:regra", "baseline:regra")]
        tops = [(f"{a.split(':')[0]}:maior média", f"{b.split(':')[0]}:maior média") for a, b in comps[-6:]]
        comps += [(a if a in point else a.replace("maior média", "regra"), b if b in point else
                   b.replace("maior média", "regra")) for a, b in tops if a in point or b in point]
        cr = [contrast_row(point, boot, {A: 1, Bm: -1}, cond=cond, A=A, B=Bm, family=cond) for A, Bm in comps]
        tests_for(cr)
        comp_rows += cr
        md += ["", "Comparações (SP máximo de teste):", "", *CONTRAST_HEADER]

        def nm(x):
            m, v = x.split(":")
            return f"{name(m)} ({v})"
        md += [table_line(r, f"{nm(r['A'])} − {nm(r['B'])}") for r in cr]
        md.append("")
        print(f"grid2 {cond} ok", flush=True)
    md += ["## Efeito do corte 2σ, modelos ajustados (regra)", "", *CONTRAST_HEADER]
    cut_rows = []
    for mu, (a, b) in CUT_PAIRS.items():
        (ra, sa, eva), (rb, sb, _) = cut_store[a], cut_store[b]
        scores = {f"{m}|{c}": s[f"{m}:regra"] for m in models for c, s in (("sem", sa), ("2s", sb))}
        p, bt = stats.bootstrap_draws(scores, ra.y, eva, B, SEED + 1)
        rs = [contrast_row(p, bt, {f"{m}|2s": 1, f"{m}|sem": -1}, mu=mu, model=m, family=mu) for m in models]
        tests_for(rs)
        cut_rows += rs
        md += [table_line(r, f"{mu}: {name(r['model'])}") for r in rs]
    write_csv(out / "grid2_comparacoes.csv", comp_rows)
    write_csv(out / "grid2_corte.csv", cut_rows)
    (out / "grid2.md").write_text("\n".join(md) + "\n")
    print(f"→ {out}/grid2.md")


# ------------------------------------------------------------------------------------------------ 5. poucos rótulos
def cmd_rotulos(root=Path("results/revisao/rotulos")):
    out = OUT / "rotulos"
    fracs = [1, 10, 100]
    base = ["baseline", "deep_reg", "ae", "ae_ft"]
    md = ["# Poucos rótulos: o pré-treino do AE ajuda quando faltam rótulos? (revisão, item 6)", "",
          "O classificador vê 1 %, 10 % ou 100 % dos rótulos do fold de treino; o AE é pré-treinado no fold inteiro, "
          "sem rótulos. Validação e teste completos. 3 × 5 folds × 3 inicializações.", ""]
    rows, crs = [], []
    for cond, clabel in CONDITIONS.items():
        run = Run(root / cond)
        ev = run.events()
        keys = [f"{m}_l{p:03d}" for m in base for p in fracs]
        point, boot = stats.bootstrap_draws({k: run.scores(k) for k in keys}, run.y, ev, B, SEED)
        get = {(r["model"], r["metric"]): r for r in stats.summarize_models(point, boot)}
        nl = {k: int(np.mean([f["inits"][f["init"]].get("n_labeled", 0) for f in run.final[k]])) for k in keys}
        md += [f"## {clabel}", "", "| Modelo | " + " | ".join(f"{p} % dos rótulos (~{nl[f'baseline_l{p:03d}'] or 'todos'})"
                                                         for p in fracs) + " |", "|---|---|---|---|"]
        for m in base:
            cells = []
            for p in fracs:
                s = get[(f"{m}_l{p:03d}", "sp_max")]
                rows.append({"cond": cond, "model": m, "pct": p, **{k: s[k] for k in ("point", "sd_folds", "ci_lo",
                                                                                      "ci_hi")}})
                cells.append(f"{pct(s['point'])} ± {pct(s['sd_folds'])}")
            md.append(f"| {name(m)} | " + " | ".join(cells) + " |")
        cr = []
        for p in fracs:
            for A, Bm in (("ae", "baseline"), ("ae", "deep_reg"), ("ae_ft", "deep_reg"), ("ae_ft", "ae")):
                cr.append(contrast_row(point, boot, {f"{A}_l{p:03d}": 1, f"{Bm}_l{p:03d}": -1}, cond=cond, pct=p,
                                       A=A, B=Bm, family=cond))
        tests_for(cr)
        crs += cr
        md += ["", *CONTRAST_HEADER]
        md += [table_line(r, f"{r['pct']} %: {name(r['A'])} − {name(r['B'])}") for r in cr]
        md.append("")
        print(f"rótulos {cond} ok", flush=True)
    write_csv(out / "rotulos.csv", rows)
    write_csv(out / "rotulos_contrastes.csv", crs)
    (out / "rotulos.md").write_text("\n".join(md) + "\n")
    plt = plot_setup()
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.8), sharex=True)
    for ax, cond in zip(axes, CONDITIONS):
        for i, m in enumerate(base):
            rs = sorted((r for r in rows if r["cond"] == cond and r["model"] == m), key=lambda r: r["pct"])
            x = [r["pct"] for r in rs]
            yv = [100 * r["point"] for r in rs]
            ax.fill_between(x, [100 * r["ci_lo"] for r in rs], [100 * r["ci_hi"] for r in rs], color=COLORS[i],
                            alpha=0.12, lw=0)
            ax.plot(x, yv, marker=MARKERS[i], color=COLORS[i], lw=2, ms=7, mec=SURFACE, mew=1.5, label=name(m))
        ax.set_xscale("log")
        ax.set_xticks(fracs, [f"{p} %" for p in fracs])
        ax.set_title(CONDITIONS[cond], loc="left")
        ax.set_xlabel("rótulos usados no treino")
    axes[0].set_ylabel("SP máximo de teste (%)")
    axes[0].legend(loc="lower right", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "fig_rotulos.png", dpi=130)
    plt.close(fig)
    print(f"→ {out}/rotulos.md")


# ------------------------------------------------------------------------------------------------ 6. curvas
def stop_epoch(val_sp, patience=25):
    """Época (1-based) em que o protocolo (paciência 25) pararia, e a melhor época até ali."""
    best, wait, best_e = -1.0, 0, 0
    for e, v in enumerate(val_sp):
        if v > best + 1e-5:
            best, wait, best_e = v, 0, e
        else:
            wait += 1
            if wait >= patience:
                return e + 1, best_e + 1
    return len(val_sp), best_e + 1


def cmd_curvas(root=Path("results/revisao/curvas")):
    out = OUT / "curvas"
    out.mkdir(parents=True, exist_ok=True)
    models = ["baseline", "baseline_bn", "deep", "deep_reg"]
    md = ["# Curvas de aprendizado (revisão, item 4)", "",
          "Perda (BCE com o peso de classe do treino) e SP máximo, no fold de treino e no de validação, ao fim de cada "
          "época, em modo de avaliação; 300 épocas sem parada antecipada; 5 folds × 1 inicialização. \"Parada\" = época "
          "em que a paciência de 25 do protocolo encerraria; \"melhor\" = época do maior SP de validação até ali. "
          "Lacuna = treino − validação na melhor época (SP) e validação − treino (perda).", "",
          "| Condição | Modelo | Melhor época | Parada | SP treino / val na melhor (lacuna) | Perda treino / val "
          "na melhor (lacuna) | Lacuna de SP na época 300 | Perda val: mín → época 300 |",
          "|---|---|---|---|---|---|---|---|"]
    rows = []
    plt = plot_setup()
    for cond, clabel in CONDITIONS.items():
        final = json.loads((root / cond / "final.json").read_text())
        fig, axes = plt.subplots(2, len(models), figsize=(4 * len(models), 6.4), sharex=True, sharey="row")
        for i, m in enumerate(models):
            curves = [f["inits"][0]["curve"] for f in final[m]]
            C = {k: np.array([c[k] for c in curves]) for k in curves[0]}
            st = [stop_epoch(c["val_sp"]) for c in curves]
            e_stop, e_best = np.array([s[0] for s in st]), np.array([s[1] for s in st])
            pick = lambda k, e: np.mean([C[k][j, e[j] - 1] for j in range(len(e))])  # noqa: E731
            r = {"cond": cond, "model": m, "best_epoch": e_best.mean(), "stop_epoch": e_stop.mean(),
                 "train_sp_best": pick("train_sp", e_best), "val_sp_best": pick("val_sp", e_best),
                 "train_loss_best": pick("train_loss", e_best), "val_loss_best": pick("val_loss", e_best),
                 "gap_sp_300": (C["train_sp"][:, -1] - C["val_sp"][:, -1]).mean(),
                 "val_loss_min": C["val_loss"].min(1).mean(), "val_loss_300": C["val_loss"][:, -1].mean(),
                 "val_loss_argmin": (C["val_loss"].argmin(1) + 1).mean()}
            rows.append(r)
            md.append(f"| {clabel} | {name(m)} | {r['best_epoch']:.0f} | {r['stop_epoch']:.0f} | "
                      f"{pct(r['train_sp_best'])} / {pct(r['val_sp_best'])} ({spct(r['train_sp_best'] - r['val_sp_best'])}) | "
                      f"{r['train_loss_best']:.3f} / {r['val_loss_best']:.3f} ({r['val_loss_best'] - r['train_loss_best']:+.3f}) | "
                      f"{spct(r['gap_sp_300'])} | {r['val_loss_min']:.3f} (época {r['val_loss_argmin']:.0f}) → "
                      f"{r['val_loss_300']:.3f} |")
            ep = np.arange(1, C["train_sp"].shape[1] + 1)
            for row, (kind, lab) in enumerate((("loss", "perda (BCE)"), ("sp", "SP máximo (%)"))):
                ax = axes[row, i]
                sc = 1 if kind == "loss" else 100
                ax.plot(ep, sc * C[f"train_{kind}"].mean(0), color=COLORS[0], lw=2, label="treino")
                ax.plot(ep, sc * C[f"val_{kind}"].mean(0), color=COLORS[1], lw=2, ls="--", label="validação")
                ax.axvline(e_stop.mean(), color=MUTED, lw=1, ls=":")
                if row == 0:
                    ax.set_title(name(m), loc="left")
                    ax.text(e_stop.mean(), 0.98, " parada", transform=ax.get_xaxis_transform(), color=MUTED,
                            fontsize=8.5, va="top")
                if i == 0:
                    ax.set_ylabel(lab)
                if row == 1:
                    ax.set_xlabel("época")
        axes[0, 0].legend(loc="upper right", fontsize=9)
        fig.suptitle(f"Curvas de aprendizado — {clabel} (média de 5 folds; linha pontilhada: parada com paciência 25)",
                     x=0.01, ha="left", fontsize=11, color=MUTED)
        fig.tight_layout()
        fig.savefig(out / f"fig_curvas_{cond}.png", dpi=120)
        plt.close(fig)
    write_csv(out / "curvas.csv", rows)
    (out / "curvas.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


# ------------------------------------------------------------------------------------------------ 7. eficiência
ET_BINS = [(15, 30), (30, 50), (50, np.inf)]                 # tese p. 88 (faixas do Lorenzetti)
ETA_BINS = [(0, 0.8), (0.8, 1.37), (1.37, 1.54), (1.54, 2.37), (2.37, 2.47)]   # tese Tab. 3.3


def cmd_eficiencia(roots=(("fixa", Path("results/revisao/ablacao")), ("ajustada", Path("results/grid_r2")))):
    """P_D e P_F por faixa, com os limiares da validação, e a razão para o baseline (tese, Eq. 7.1, p. 94)."""
    out = OUT / "eficiencia"
    models = ["baseline", "deep_reg"]
    md = ["# Eficiência por faixa de E_T e |η| (revisão, item 6)", "",
          "Como nas Figs. 7.2 e 7.3 da tese (p. 94): P_D (elétrons) e P_F (jatos) por faixa, no ponto de operação com "
          "o limiar calibrado na validação, média dos 15 modelos; IC 95 % por bootstrap de eventos; razão R = ε_modelo "
          "/ ε_baseline (Eq. 7.1). Faixas de E_T da tese para o Lorenzetti (p. 88) e de |η| do NeuralRinger "
          "(Tab. 3.3). O limiar é um só para todas as faixas (como no trigger), então o P_D de cada faixa muda "
          "de um modelo para outro: comparar P_F numa faixa é comparar modelos em P_D diferentes. Faixas com poucos "
          "jatos (|η| 1,37–1,54 e 2,37–2,47, < 80 jatos) têm IC muito largo; a razão é indefinida quando o baseline "
          "não aceita nenhum jato da faixa (\"—\").", ""]
    rows = []
    rng_seed = SEED
    for vlabel, root in roots:
        for cond, clabel in CONDITIONS.items():
            run = Run(root / cond)
            ev = run.events()
            et, aeta = run.z["et_test"], np.abs(run.z["eta_test"])
            for var, bins, vals in (("E_T", ET_BINS, et), ("|η|", ETA_BINS, aeta)):
                for lo, hi in bins:
                    sel = (vals >= lo) & (vals < hi)
                    if sel.sum() == 0:
                        continue
                    y = run.y[sel]
                    for op in OPS:
                        per = {}
                        for m in models:
                            thr = [t[op] for t in run.thresholds(m)]
                            acc = np.array([(s[sel] >= t) for s, t in zip(run.scores(m), thr)], float)  # J × n
                            per[m] = acc.mean(0)                     # fração dos 15 modelos que aceitam cada cluster
                        # bootstrap por evento dentro da faixa
                        evs = stats.event_index(ev[sel])
                        draws = {m: {"pd": [], "pf": []} for m in models}
                        for W in stats.bootstrap_weights(evs, 1000, np.random.default_rng(rng_seed)):
                            for m in models:
                                for lab, cls in (("pd", 1), ("pf", 0)):
                                    k = y == cls
                                    draws[m][lab].append((W[:, k] * per[m][k]).sum(1) / np.maximum(W[:, k].sum(1), 1))
                        for m in models:
                            for lab, cls in (("pd", 1), ("pf", 0)):
                                k = y == cls
                                d = np.concatenate(draws[m][lab])
                                base_d = np.concatenate(draws["baseline"][lab])
                                pt = per[m][k].mean() if k.any() else np.nan
                                base_pt = per["baseline"][k].mean() if k.any() else np.nan
                                # razão indefinida quando o baseline não aceita nenhum jato da faixa (P_F = 0): sem
                                # ponto se P_F_baseline = 0; sem IC se mais de 2,5 % das réplicas têm denominador 0
                                ok = base_d > 0
                                r_d = d[ok] / base_d[ok]
                                no_ci = (~ok).mean() > 0.025
                                rows.append({"versao": vlabel, "cond": cond, "var": var, "lo": lo, "hi": hi, "op": op,
                                             "model": m, "rate": lab, "n": int(k.sum()), "point": pt,
                                             "ci_lo": np.quantile(d, 0.025), "ci_hi": np.quantile(d, 0.975),
                                             "ratio": pt / base_pt if base_pt > 0 else np.nan,
                                             "ratio_lo": np.nan if no_ci else np.quantile(r_d, 0.025),
                                             "ratio_hi": np.nan if no_ci else np.quantile(r_d, 0.975)})
            print(f"eficiência {vlabel} {cond} ok", flush=True)
    write_csv(out / "eficiencia.csv", rows)
    for vlabel, _ in roots:
        md += [f"## Configuração {vlabel}, ponto Tight", ""]
        for cond, clabel in CONDITIONS.items():
            md += [f"### {clabel}", "", "| Faixa | n elétrons / jatos | P_D baseline | P_D DeepNN + Regul. | P_F baseline | "
                   "P_F DeepNN + Regul. | R(P_F) [IC 95 %] |", "|---|---|---|---|---|---|---|"]
            for var, bins in (("E_T", ET_BINS), ("|η|", ETA_BINS)):
                for lo, hi in bins:
                    g = {(r["model"], r["rate"]): r for r in rows if r["versao"] == vlabel and r["cond"] == cond
                         and r["var"] == var and r["lo"] == lo and r["op"] == "tight"}
                    if not g:
                        continue
                    f = lambda r: f"{pct(r['point'], 1)} [{pct(r['ci_lo'], 1)}; {pct(r['ci_hi'], 1)}]"  # noqa: E731
                    rr = g[("deep_reg", "pf")]
                    hi_s = "∞" if not np.isfinite(hi) else f"{hi:g}"
                    md.append(f"| {var} {lo:g}–{hi_s} | {g[('baseline', 'pd')]['n']} / {g[('baseline', 'pf')]['n']} | "
                              f"{f(g[('baseline', 'pd')])} | {f(g[('deep_reg', 'pd')])} | {f(g[('baseline', 'pf')])} | "
                              f"{f(rr)} | {ratio_txt(rr)} |")
            md.append("")
    (out / "eficiencia.md").write_text("\n".join(md) + "\n")
    fig_eficiencia(rows, out)
    print(f"→ {out}/eficiencia.md")


def ratio_txt(r):
    """R [IC]; "—" quando a razão é indefinida (baseline com P_F = 0 na faixa ou em muitas réplicas)."""
    if not np.isfinite(r["ratio"]):
        return "— (P_F baseline = 0)"
    if not np.isfinite(r["ratio_lo"]):
        return f"{r['ratio']:.2f} [—]"
    return f"{r['ratio']:.2f} [{r['ratio_lo']:.2f}; {r['ratio_hi']:.2f}]"


def fig_eficiencia(rows, out):
    plt = plot_setup()
    for vlabel in sorted({r["versao"] for r in rows}):
        fig, axes = plt.subplots(2, 4, figsize=(16, 6.5))
        for col, cond in enumerate(CONDITIONS):
            for row, rate in enumerate(("pd", "pf")):
                ax = axes[row, col]
                for i, m in enumerate(("baseline", "deep_reg")):
                    rs = [r for r in rows if r["versao"] == vlabel and r["cond"] == cond and r["var"] == "E_T"
                          and r["op"] == "tight" and r["model"] == m and r["rate"] == rate]
                    x = np.arange(len(rs)) + (i - 0.5) * 0.18
                    yv = np.array([100 * r["point"] for r in rs])
                    lo = yv - np.array([100 * r["ci_lo"] for r in rs])
                    hi = np.array([100 * r["ci_hi"] for r in rs]) - yv
                    ax.errorbar(x, yv, yerr=[lo, hi], fmt=MARKERS[i * 2], color=COLORS[i * 2], ms=7, mec=SURFACE,
                                mew=1.5, lw=2, capsize=0, label=name(m))
                ax.set_xticks(range(len(ET_BINS)), ["15–30", "30–50", "≥ 50"])
                if row == 0:
                    ax.set_title(CONDITIONS[cond], loc="left")
                if col == 0:
                    ax.set_ylabel("P_D, Tight (%)" if rate == "pd" else "P_F, Tight (%)")
                if row == 1:
                    ax.set_xlabel("E_T (GeV)")
        axes[0, 0].legend(loc="lower right", fontsize=9)
        fig.suptitle(f"P_D e P_F por faixa de E_T, ponto Tight (limiar da validação), configuração {vlabel}; "
                     "barras: IC 95 % bootstrap", x=0.01, ha="left", fontsize=11, color=MUTED)
        fig.tight_layout()
        fig.savefig(out / f"fig_eficiencia_et_{vlabel}.png", dpi=120)
        plt.close(fig)


# ------------------------------------------------------------------------------------------------ main
def main():
    cmds = {"ic": cmd_ic, "empates": cmd_empates, "ablacao": cmd_ablacao, "grid2": cmd_grid2,
            "rotulos": cmd_rotulos, "curvas": cmd_curvas, "eficiencia": cmd_eficiencia}
    args = sys.argv[1:] or ["tudo"]
    for a in args:
        for c in (cmds if a == "tudo" else [a]):
            cmds[c]()


if __name__ == "__main__":
    main()
