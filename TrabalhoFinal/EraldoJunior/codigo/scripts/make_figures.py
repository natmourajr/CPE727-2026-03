#!/usr/bin/env python
"""Figuras do trabalho final, a partir dos resultados já calculados (não treina nada).

Requer as pastas results/{mu0,mu0_l0,mu250_300,mu250_300_l0} com scores.npz, table.csv e os arquivos de
scripts/analyze_same_pd.py. Saída em relatorio/figuras/.

  python scripts/make_figures.py
"""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter

from tfdl import metrics
from tfdl import plotfmt  # noqa: E402

plotfmt.install()                                    # símbolos em mathtext (P_D, R_had, D_KL…)

import sys

# --artigo: versão para o LaTeX (sem título nem nota, que vão na legenda; fundo branco; PDF vetorial)
PAPER = "--artigo" in sys.argv
OUT = Path("relatorio/artigo/figuras" if PAPER else "relatorio/figuras")
MODELS = ["baseline", "deep", "deep_reg", "ae"]
SHORT = {"baseline": "Baseline", "deep": "DeepNN", "deep_reg": "DeepNN + Regul.", "ae": "AE + Classif."}
SERIES = ["#2a78d6", "#eb6834", "#1baf7a"]     # paleta categórica validada, em ordem fixa
SURFACE, TEXT, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
if PAPER:
    SURFACE = "#ffffff"
    plt.rcParams["pdf.fonttype"] = 42      # TrueType embutida (o IEEE rejeita Type 3)
VARS = {"reta": r"$R_\eta$", "eratio": r"$E_{ratio}$", "rhad": r"$R_{had}$"}
N_FOLDS = 5

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE, "font.size": 13,
    "text.color": TEXT, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": TEXT,
    "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "axes.grid": True, "axes.grid.axis": "x", "grid.color": GRID, "grid.linewidth": 1, "axes.axisbelow": True,
    "axes.titlesize": 14, "axes.titleweight": "bold", "ytick.left": False, "xtick.bottom": False,
    "legend.frameon": False,
})
COMMA = FuncFormatter(lambda v, _: f"{v:g}".replace(".", ","))


def pair(cell):
    mean, std = cell.split("±")
    return float(mean) * 100, float(std) * 100


def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def sp_table(folder):
    return {r["model"]: pair(r["sp_max"]) for r in read_csv(f"results/{folder}/table.csv") if r["split"] == "test"}


def same_pd(folder, op):
    return {r["model"]: pair(r[f"{op}_pf"]) for r in read_csv(f"results/{folder}/table_same_pd.csv")}


def t_table(folder):
    out = {}
    rows = read_csv(f"results/{folder}/gi_same_pd.csv")
    for var in VARS:
        for m in MODELS:
            for op in ("tight", "medium"):
                v = np.array([float(r["t"]) for r in rows if r["var"] == var and r["model"] == m and r["op"] == op])
                out[var, m, op] = v.mean(), v.std(ddof=1)
    return out


def dot(ax, x, y, err, color, label=None, lims=None):
    lo, hi = x - err, x + err
    if lims:
        lo, hi = max(lo, lims[0]), min(hi, lims[1])
    ax.errorbar([x], [y], xerr=[[x - lo], [hi - x]], fmt="none", ecolor=color, elinewidth=2, zorder=2)
    ax.plot([x], [y], "o", ms=10, color=color, mec=SURFACE, mew=2, label=label, zorder=3, clip_on=False)


def model_axis(ax):
    ax.set_yticks(range(len(MODELS)), [SHORT[m] for m in MODELS])
    ax.set_ylim(len(MODELS) - 0.5, -0.5)
    ax.xaxis.set_major_formatter(COMMA)


def finish(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / (name.replace(".png", ".pdf") if PAPER else name), dpi=200)
    plt.close(fig)


def frame(fig, title, handles, labels, note):
    """Título, legenda numa linha própria abaixo dele e nota de rodapé, sem sobrepor os painéis."""
    height = fig.get_figheight()
    if PAPER:
        fig.legend(handles, labels, loc="upper left", ncol=len(labels), bbox_to_anchor=(0.004, 1.0))
        fig.tight_layout(rect=(0, 0, 1, 1 - 0.45 / height))
        return
    fig.suptitle(title, x=0.012, y=1 - 0.12 / height, ha="left", va="top", fontsize=17, fontweight="bold")
    fig.legend(handles, labels, loc="upper left", ncol=len(labels), bbox_to_anchor=(0.004, 1 - 0.5 / height))
    fig.text(0.012, 0.012, note, color=MUTED, fontsize=11)
    fig.tight_layout(rect=(0, 0.42 / height, 1, 1 - 0.85 / height))


def dumbbell_panels(panels, xlabel, title, labels, note, name, xlim, label_row="deep_reg", ndigits=1):
    fig, axes = plt.subplots(1, len(panels), figsize=(13, 5.2), sharey=True, sharex=True)
    for ax, (panel_title, a, b) in zip(axes, panels):
        for y, m in enumerate(MODELS):
            ax.plot([a[m][0], b[m][0]], [y, y], color=GRID, lw=3, zorder=1)
            dot(ax, *[a[m][0], y, a[m][1]], SERIES[0], labels[0] if y == 0 else None)
            dot(ax, *[b[m][0], y, b[m][1]], SERIES[1], labels[1] if y == 0 else None)
            if m == label_row:
                low, high = sorted((a[m][0], b[m][0]))
                for value, dx, ha in ((low, -3, "right"), (high, 3, "left")):
                    ax.annotate(f"{value:.{ndigits}f}".replace(".", ","), (value, y), xytext=(dx, 11),
                                textcoords="offset points", ha=ha, fontsize=12)
        ax.set_title(panel_title, loc="left")
        ax.set_xlabel(xlabel)
        ax.set_xlim(*xlim)
        model_axis(ax)
    handles, legend_labels = axes[0].get_legend_handles_labels()
    frame(fig, title, handles, legend_labels, note)
    finish(fig, name)


def fig_sp():
    dumbbell_panels(
        [("Anéis sem corte", sp_table("mu0"), sp_table("mu250_300")),
         ("Anéis com corte 2σ", sp_table("mu0_l0"), sp_table("mu250_300_l0"))],
        "SP máximo no teste (%)", "De µ = 0 para µ = 300, o SP cai de 9 a 11 pontos; o DeepNN + Regul. perde menos",
        ("µ = 0", "µ = 300 (treino em µ = 250)"),
        "Barras: desvio padrão entre 5 folds. O treino com pileup também usou menos clusters (7435 contra 11617).",
        "fig1_sp_pileup.png", (80, 99))


def fig_pf():
    panels = [(f"{name} (P_D = {pd} %)", same_pd("mu250_300", op), same_pd("mu250_300_l0", op))
              for name, pd, op in (("Tight", 90, "tight"), ("Medium", 95, "medium"), ("Loose", 99, "loose"))]
    dumbbell_panels(
        panels, "Jatos aceitos, P_F (%), menor é melhor",
        "Com a mesma eficiência para elétrons, o corte 2σ reduz os jatos aceitos nas DeepNN",
        ("Anéis sem corte", "Anéis com corte 2σ"),
        "µ = 300. Limiar ajustado no próprio teste para igualar P_D: diagnóstico, não ponto de operação utilizável. "
        "Barras: desvio entre 5 folds.",
        "fig2_pf_mesmo_pd.png", (5, 58))


def fig_t():
    a, b = t_table("mu0"), t_table("mu250_300")
    fig, axes = plt.subplots(3, 2, figsize=(12, 8.6), sharex=True, sharey=True)
    for i, (var, var_label) in enumerate(VARS.items()):
        for j, (op, op_name) in enumerate((("tight", "Tight"), ("medium", "Medium"))):
            ax = axes[i, j]
            for y, m in enumerate(MODELS):
                for table, color, dy, label in ((a, SERIES[0], -0.14, "µ = 0"), (b, SERIES[1], 0.14, "µ = 300")):
                    mean, std = table[var, m, op]
                    dot(ax, mean, y + dy, std, color, label if y == 0 else None, lims=(0, 1))
            ax.set_xlim(-0.04, 1.04)
            model_axis(ax)
            if i == 0:
                ax.set_title(op_name, loc="left")
            if j == 0:
                ax.set_ylabel(var_label, rotation=0, labelpad=26, fontsize=17, color=TEXT, va="center")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.supxlabel("t: 0 = perfil do baseline Tight, 1 = perfil do baseline Loose", color=MUTED, fontsize=13, y=0.04)
    frame(fig, "Com pileup, em Tight, as redes profundas ficam mais perto do baseline em $R_\\eta$ e $E_{ratio}$",
          handles, labels,
          "Anéis sem corte; todos os modelos no mesmo P_D. Barras: desvio entre 5 folds. "
          "A curva de referência é refeita em cada µ.")
    finish(fig, "fig3_gi_t.png")


def kl_table(folder):
    """D_KL residual (x 10^3) por variável, modelo e ponto: média e desvio entre os folds (gi_same_pd.csv)."""
    out = {}
    rows = read_csv(f"results/{folder}/gi_same_pd.csv")
    for var in VARS:
        for m in MODELS:
            for op in ("tight", "medium"):
                v = np.array([float(r["kl"]) for r in rows if r["var"] == var and r["model"] == m and r["op"] == op])
                out[var, m, op] = v.mean() * 1e3, v.std(ddof=1) * 1e3
    return out


def fig_dkl():
    """D_KL residual no mesmo P_D, mesmo desenho da fig3 (Tight e Medium; µ = 0 e 300)."""
    a, b = kl_table("mu0"), kl_table("mu250_300")
    fig, axes = plt.subplots(3, 2, figsize=(12, 8.6), sharex=True, sharey=True)
    for i, (var, var_label) in enumerate(VARS.items()):
        for j, (op, op_name) in enumerate((("tight", "Tight"), ("medium", "Medium"))):
            ax = axes[i, j]
            for y, m in enumerate(MODELS):
                for table, color, dy, label in ((a, SERIES[0], -0.14, "µ = 0"), (b, SERIES[1], 0.14, "µ = 300")):
                    mean, std = table[var, m, op]
                    dot(ax, mean, y + dy, std, color, label if y == 0 else None, lims=(0, 10))
            ax.set_xlim(-0.08, 3.3)
            model_axis(ax)
            if i == 0:
                ax.set_title(op_name, loc="left")
            if j == 0:
                ax.set_ylabel(var_label, rotation=0, labelpad=26, fontsize=17, color=TEXT, va="center")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.supxlabel("D_KL residual (× 10⁻³): 0 = perfil sobre a régua; maior = perfil que a régua não descreve",
                  color=MUTED, fontsize=13, y=0.04)
    frame(fig, "D_KL residual: quanto o perfil aceito sai da régua do baseline", handles, labels,
          "Anéis sem corte; todos os modelos no mesmo P_D. Barras: desvio entre 5 folds. "
          "Baseline em Tight = 0 por construção (é a ponta da régua).")
    finish(fig, "fig5_gi_dkl.png")


def mean_hist(z, model, op, var, edges):
    y = z["y_test"]
    hists = []
    for k in range(N_FOLDS):
        score = z[f"{model}_fold{k}"]
        thr = metrics.threshold_for_pd(score[y == 1], metrics.OPERATING_POINTS[op])
        sel = z[f"ss_{var}"][(y == 1) & (score >= thr)]
        hists.append(np.histogram(sel, edges)[0])
    return np.mean(hists, axis=0)


def fig_profile(var):
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 6.8), sharex="col", gridspec_kw={"height_ratios": [3, 1.25]})
    curves = (("baseline", "tight", "Baseline Tight", SERIES[0]), ("baseline", "loose", "Baseline Loose", SERIES[1]),
              ("deep_reg", "tight", "DeepNN + Regul. Tight", SERIES[2]))
    for j, (folder, title) in enumerate((("mu0", "µ = 0"), ("mu250_300", "µ = 300"))):
        z = np.load(f"results/{folder}/scores.npz")
        values = z[f"ss_{var}"][z["y_test"] == 1]
        lo, hi = np.quantile(values, (0.01, 0.99))
        edges = np.linspace(lo, hi, 31)
        centers, width = (edges[:-1] + edges[1:]) / 2, edges[1] - edges[0]
        hists = {(m, op): mean_hist(z, m, op, var, edges) for m, op, _, _ in curves}
        ref = hists["baseline", "tight"]
        for m, op, label, color in curves:
            h = hists[m, op]
            axes[0, j].step(centers, h / h.sum() / width, where="mid", color=color, lw=2, label=label)
            ok = ref >= 30
            ratio = np.full(len(h), np.nan)
            ratio[ok] = (h[ok] / h.sum()) / (ref[ok] / ref.sum())
            axes[1, j].step(centers, ratio, where="mid", color=color, lw=2)
        axes[0, j].set_title(title, loc="left")
        axes[1, j].set_xlabel(VARS[var], fontsize=16, color=TEXT)
        axes[1, j].set_ylim(0.6, 1.4)
        for ax in axes[:, j]:
            ax.grid(axis="y", color=GRID)
            ax.tick_params(axis="y", colors=MUTED)
            ax.xaxis.set_major_formatter(COMMA)
            ax.yaxis.set_major_formatter(COMMA)
    axes[0, 0].set_ylabel("Densidade")
    axes[1, 0].set_ylabel("Razão ao\nBaseline Tight")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    frame(fig, f"Perfil de {VARS[var]} dos elétrons aceitos, com e sem pileup", handles, labels,
          "Anéis sem corte; mesmo P_D no teste; média de 5 folds. Eixos diferentes em cada coluna. "
          "Razão só em bins com ≥ 30 elétrons no Baseline Tight.")
    finish(fig, f"fig4_perfil_{var}.png")


def main():
    fig_sp()
    fig_pf()
    fig_t()
    for var in ("reta", "rhad"):
        fig_profile(var)


if __name__ == "__main__":
    main()
