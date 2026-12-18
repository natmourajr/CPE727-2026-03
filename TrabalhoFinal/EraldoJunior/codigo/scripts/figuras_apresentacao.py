#!/usr/bin/env python
"""Figuras da apresentação final (CPE727), a partir de resultados já calculados. Não treina nada.

Gera em figuras/apresentacao/ (PNG 16:9 e PDF vetorial):

- 6 figuras novas: fig1 (pipeline do professor), fig2 (todos os modelos numa régua), fig3 (decomposição da
  vantagem do artigo), fig4 (a vantagem encolhe), fig5 (ROC com Tight/Medium/Loose e o SP máximo), fig6 (P_D em
  300 × alvo);
- slide33_gi_todos (geometria da informação em todos os modelos);
- versões para slide de figuras existentes que ficam ilegíveis no projetor, com os mesmos dados, sem sobrescrever as originais;
- fontes.md: de que arquivo vem cada figura; para arquivos não versionados (results/), o sha256.

Paleta e estilo de scripts/make_figures.py; fonte maior, para leitura a ~3 m.

  python scripts/figuras_apresentacao.py
"""
from __future__ import annotations

import csv
import gzip
import hashlib
import json
import sys
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tfdl import plotfmt

plotfmt.install()                                    # símbolos em mathtext (P_D, R_had, D_KL…)
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
from matplotlib.ticker import FuncFormatter

OUT = Path("figuras/apresentacao")
R = Path("relatorio/resultados")
SERIES = ["#2a78d6", "#eb6834", "#1baf7a"]     # paleta categórica validada de make_figures.py, em ordem fixa
SURFACE, TEXT, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
REF = "#8d8b86"                                 # referências (cortes, regressão logística): neutro
W, H = 13.333, 7.5                              # 16:9
CONDS = {"mu0": "µ = 0, sem corte", "mu0_l0": "µ = 0, corte 2σ", "mu250_300": "250 → 300, sem corte",
         "mu250_300_l0": "250 → 300, corte 2σ"}
LAYERS = [("PS", 0, 8), ("EM1", 8, 72), ("EM2", 72, 80), ("EM3", 80, 88), ("HAD1", 88, 92), ("HAD2", 92, 96),
          ("HAD3", 96, 100)]                    # CaloRingsBuilder.py, commit e3b889f

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE, "font.size": 15,
    "text.color": TEXT, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": TEXT,
    "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "axes.grid": True, "axes.grid.axis": "x", "grid.color": GRID, "grid.linewidth": 1, "axes.axisbelow": True,
    "axes.titlesize": 16, "axes.titleweight": "bold", "axes.titlelocation": "left", "ytick.left": False,
    "xtick.bottom": False, "legend.frameon": False, "pdf.fonttype": 42, "ps.fonttype": 42,
})
COMMA = FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",").replace("-", "−"))
LEG_Y, LEG_Y_SUB = 0.925, 0.875                # altura da legenda sem e com subtítulo
SOURCES: dict[str, list[str]] = {}


def br(x, d=1):
    return f"{x:.{d}f}".replace(".", ",").replace("-", "−")


def src(fig_name, *paths):
    """Registra as fontes de uma figura; arquivos fora de relatorio/ (não versionados) levam o sha256."""
    out = SOURCES.setdefault(fig_name, [])
    for p in map(Path, paths):
        if not p.exists():
            raise FileNotFoundError(p)
        if str(p).startswith("results/"):
            out.append(f"`{p}` (não versionado; sha256 `{hashlib.sha256(p.read_bytes()).hexdigest()}`)")
        else:
            out.append(f"`{p}`")


def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def frame(fig, title, note, top=0.86, bottom=0.12, subtitle=None):
    """Título (a conclusão), subtítulo opcional e nota de rodapé quebrada para caber na largura do slide."""
    if len(title) > 80:
        print(f"  aviso: título com {len(title)} caracteres: {title}")
    fig.suptitle(title, x=0.012, y=0.985, ha="left", va="top", fontsize=19, fontweight="bold")
    if subtitle:
        fig.text(0.012, 0.925, subtitle, ha="left", va="top", fontsize=15, color=MUTED)
    lines = [w for par in note.split("\n") for w in textwrap.wrap(par, 142)]
    fig.text(0.012, 0.012, "\n".join(lines), color=MUTED, fontsize=11.5, va="bottom", linespacing=1.3)
    fig.subplots_adjust(top=top, bottom=max(bottom, 0.095 + 0.028 * len(lines)))


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.png", dpi=150)
    fig.savefig(OUT / f"{name}.pdf")
    plt.close(fig)
    print(f"→ {OUT}/{name}.png")


def layer_axis(ax, which="x"):
    centers = [(a + b - 1) / 2 for _, a, b in LAYERS]
    for _, a, _ in LAYERS[1:]:
        (ax.axvline if which == "x" else ax.axhline)(a - 0.5, color=MUTED, lw=0.8, ls=":")
    if which == "x":
        ax.set_xticks(centers, [n for n, _, _ in LAYERS], fontsize=12)
        ax.set_xlim(-0.5, 99.5)
    else:
        ax.set_yticks(centers, [n for n, _, _ in LAYERS], fontsize=12)


# ------------------------------------------------------------------------------------------------ fig 1
def fig1_pipeline():
    steps = [
        ("1. Dor ou problema", "trigger: separar elétron\nde jato sob empilhamento", "D1–D2"),
        ("2. Projeto", "4 modelos da ementa\nk = 5, separado por evento\nSP, P_D e P_F", "D3–D9"),
        ("3. Dados", "Lorenzetti: 6000 Z→ee\n+ 6000 jatos\nµ = 0, 250 e 300\nauditoria: 0 duplicatas", "D10–D17"),
        ("4. Pré-processamento", "anéis ÷ Σ|r|\nexploração só no\ndesenvolvimento\nz-score como controle",
         "D18–D23"),
        ("5. Modelagem", "grid só na validação\nablação · treino da tese\nreferências: regressão\nlogística, dummy, GB",
         "D24–D43"),
        ("6. Avaliação", "SP máximo + AUC\nTight / Medium / Loose\npareado: Nadeau–Bengio\n+ bootstrap + Holm",
         "D44–D51"),
        ("7. Implementação", "custo por candidato\nMLflow + testes\nautomáticos", "D52–D54"),
    ]
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_axis_off()
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    bw, bh, gap = 2.9, 2.5, 0.38
    rows = [(steps[:4], 3.95), (steps[4:], 0.75)]
    pos = []
    for items, y in rows:
        x0 = (W - (len(items) * bw + (len(items) - 1) * gap)) / 2
        for i, s in enumerate(items):
            pos.append((x0 + i * (bw + gap), y, s))
    for k, (x, y, (title, body, dref)) in enumerate(pos):
        color = SERIES[1] if k == 2 else SERIES[0]
        ax.add_patch(FancyBboxPatch((x, y), bw, bh, boxstyle="round,pad=0.02,rounding_size=0.12", lw=2.5,
                                    ec=color, fc=SURFACE))
        ax.text(x + 0.15, y + bh - 0.18, title, fontsize=15.5, fontweight="bold", va="top")
        ax.text(x + 0.15, y + bh - 0.66, body, fontsize=13.5, va="top", color=TEXT, linespacing=1.3)
        ax.text(x + bw - 0.15, y + 0.13, dref, fontsize=12.5, ha="right", va="bottom", color=MUTED)
        if k == 2:
            ax.text(x + 0.15, y + 0.13, "~70 % do tempo", fontsize=12.5, va="bottom", color=SERIES[1],
                    fontweight="bold")
    arrow = dict(arrowstyle="-|>", mutation_scale=18, lw=2, color=MUTED)
    for (xa, ya, _), (xb, yb, _) in zip(pos[:3], pos[1:4]):
        ax.add_patch(FancyArrowPatch((xa + bw + 0.03, ya + bh / 2), (xb - 0.03, yb + bh / 2), **arrow))
    for (xa, ya, _), (xb, yb, _) in zip(pos[4:6], pos[5:7]):
        ax.add_patch(FancyArrowPatch((xa + bw + 0.03, ya + bh / 2), (xb - 0.03, yb + bh / 2), **arrow))
    x4, y4, _ = pos[3]                       # da etapa 4 à 5, pelo corredor entre as linhas
    x5, y5, _ = pos[4]
    ymid = (y4 + y5 + bh) / 2
    ax.plot([x4 + bw / 2, x4 + bw / 2, x5 + bw / 2], [y4 - 0.03, ymid, ymid], color=MUTED, lw=2)
    ax.add_patch(FancyArrowPatch((x5 + bw / 2, ymid), (x5 + bw / 2, y5 + bh + 0.03), **arrow))
    ax.text(0.16, H - 0.18, "O pipeline do professor aplicado ao trabalho: cada etapa tem decisões registradas",
            fontsize=19, fontweight="bold", va="top")
    ax.text(0.16, H - 0.68, "Etapas de \"Uso moderno dos dados\"; D = decisão numerada",
            fontsize=15, color=MUTED, va="top")
    ax.text(0.16, 0.15, "Adaptado de CPE727, aula 1, slide 13 (\"Uso moderno dos dados\"). GB = gradient boosting.", fontsize=11.5, color=MUTED)
    save(fig, "fig1_pipeline")


# ------------------------------------------------------------------------------------------------ fig 2
FAM = {"ref": REF, "base": SERIES[0], "deep": SERIES[1], "gb": SERIES[2]}
CFG_MARK = {"artigo": ("o", "none"), "ajustada": ("o", "full"), "tese": ("D", "full"), "—": ("s", "full")}
RULER = [  # (nome na tabela, rótulo, família, configuração, (arquivo de IC, chave))
    ("Corte em E_ratio", "Corte em E_ratio", "ref", "—", ("eda", "cut_eratio")),
    ("Regressão logística", "Regressão logística", "ref", "ajustada", ("eda", "logreg")),
    ("Baseline (fixa)", "Baseline (artigo)", "base", "artigo", ("eda", "baseline_fixa")),
    ("Baseline (ajustado)", "Baseline (ajustado)", "base", "ajustada", ("eda", "baseline_ajustado")),
    ("Baseline (protocolo da tese)", "Baseline (tese)", "base", "tese", ("tese", "baseline_tese")),
    ("Baseline + BN (ajustado)", "Baseline + BN (ajustado)", "base", "ajustada", ("eda", "baseline_bn_ajustado")),
    ("Baseline + BN (protocolo da tese)", "Baseline + BN (tese)", "base", "tese", ("tese", "baseline_bn_tese")),
    ("AE + Classif. (fixa)", "AE + Classif. (artigo)", "deep", "artigo", None),
    ("AE + Classif. (ajustado)", "AE + Classif. (ajustado)", "deep", "ajustada", None),
    ("DeepNN (fixa)", "DeepNN (artigo)", "deep", "artigo", None),
    ("DeepNN (ajustada)", "DeepNN (ajustada)", "deep", "ajustada", None),
    ("DeepNN + Regul. (fixa)", "DeepNN + Regul. (artigo)", "deep", "artigo", ("eda", "deep_reg_fixa")),
    ("DeepNN + Regul. (ajustada)", "DeepNN + Regul. (ajustada)", "deep", "ajustada", ("eda", "deep_reg_ajustada")),
    ("DeepNN + Regul. (protocolo da tese)", "DeepNN + Regul. (tese)", "deep", "tese", ("tese", "deep_reg_tese")),
    ("Gradient boosting (100 anéis)", "Gradient boosting", "gb", "ajustada", ("aud", "hgb")),
]
TAB = R / "auditoria/analise/tabela_modelos_auditoria.csv"
IC_FILES = {"eda": R / "eda/analise/ic_modelos.csv", "aud": R / "auditoria/analise/ic_modelos.csv",
            "tese": R / "auditoria/analise/tese_ic_modelos.csv"}


def model_table():
    return {(r["cond"], r["model"]): r for r in read_csv(TAB)}


def ic_table():
    out = {}
    for k, p in IC_FILES.items():
        for r in read_csv(p):
            if r["metric"] == "sp_max" and r["ci_lo"]:
                out[(k, r["cond"], r["model"])] = (100 * float(r["ci_lo"]), 100 * float(r["ci_hi"]))
    return out


def ruler_panel(ax, cond, tab, ic, show_labels):
    vals = []
    for y, (key, label, fam, cfg, ick) in enumerate(RULER):
        r = tab[(cond, key)]
        m, sd = 100 * float(r["sp_test_max"]), 100 * float(r["sp_sd"])
        vals.append(m)
        color = FAM[fam]
        if ick and (ick[0], cond, ick[1]) in ic:
            lo, hi = ic[(ick[0], cond, ick[1])]
            ax.plot([lo, hi], [y, y], color=color, lw=1.2, alpha=0.6, zorder=1)
        ax.plot([m - sd, m + sd], [y, y], color=color, lw=5, solid_capstyle="round", alpha=0.45, zorder=2)
        mk, fill = CFG_MARK[cfg]
        ax.plot([m], [y], mk, ms=11, color=color, mfc=color if fill == "full" else SURFACE, mew=2.2, zorder=3)
        ax.annotate(br(m), (m, y), xytext=(9, 0), textcoords="offset points", va="center", fontsize=12.5,
                    color=TEXT)
    ax.set_yticks(range(len(RULER)), [r[1] for r in RULER] if show_labels else [], fontsize=13.5)
    ax.set_ylim(len(RULER) - 0.5, -0.6)
    lo = min(v for v in vals if v > 82)
    ax.set_xlim(np.floor(lo) - 0.5, max(vals) + 1.3)
    ax.xaxis.set_major_formatter(COMMA)
    ax.set_xlabel("SP máximo no teste (%)")
    ax.set_title(CONDS[cond])
    out = {k: 100 * float(tab[(cond, k)]["sp_test_max"]) for k in
           ("Dummy stratified (nota aleatória)", "Corte em R_had", "Corte em R_η")}
    return (f"{CONDS[cond]}: dummy {br(out['Dummy stratified (nota aleatória)'])}, corte em R_η "
            f"{br(out['Corte em R_η'])}, corte em R_had {br(out['Corte em R_had'])}")


def legend_ruler(fig):
    h = [Line2D([], [], marker="o", ls="none", ms=10, color=MUTED, mfc=SURFACE, mew=2, label="artigo"),
         Line2D([], [], marker="o", ls="none", ms=10, color=MUTED, label="ajustada (grid)"),
         Line2D([], [], marker="D", ls="none", ms=9, color=MUTED, label="treino da tese"),
         Line2D([], [], color=FAM["base"], lw=5, label="Baseline"),
         Line2D([], [], color=FAM["deep"], lw=5, label="redes profundas"),
         Line2D([], [], color=FAM["gb"], lw=5, label="gradient boosting"),
         Line2D([], [], color=REF, lw=5, label="referências simples")]
    fig.legend(handles=h, loc="upper left", ncol=7, bbox_to_anchor=(0.005, 0.925), fontsize=12.5,
               handlelength=1.4, columnspacing=1.1)


def fig2_regua():
    tab, ic = model_table(), ic_table()
    b = {c: (100 * float(tab[(c, "Baseline (fixa)")]["sp_test_max"]),
             100 * float(tab[(c, "Baseline (protocolo da tese)")]["sp_test_max"])) for c in CONDS}
    gain = [b[c][1] - b[c][0] for c in ("mu0", "mu250_300")]
    for name, conds in (("fig2_regua", ("mu0", "mu250_300")), ("fig2b_regua_2sigma", ("mu0_l0", "mu250_300_l0"))):
        fig, axes = plt.subplots(1, 2, figsize=(W, H))
        outs = [ruler_panel(axes[i], c, tab, ic, show_labels=(i == 0)) for i, c in enumerate(conds)]
        g = [b[c][1] - b[c][0] for c in conds]
        best = all(max(RULER, key=lambda r: float(tab[(c, r[0])]["sp_test_max"]))[2] == "gb" for c in conds)
        rise = f"só mudando o treino, o baseline sobe {br(min(g))}–{br(max(g))} pontos"
        if name != "fig2_regua":
            title = f"Com corte 2σ, {rise}"
        else:
            title = f"O gradient boosting lidera; {rise}" if best else rise[0].upper() + rise[1:]
        legend_ruler(fig)
        frame(fig, title, "Ponto: média dos 15 modelos (validação cruzada 3 × 5); barra grossa: ± entre os 15 "
              "modelos (variação do treino); linha fina: IC 95 % do teste (bootstrap por evento), quando calculado. "
              f"Fora da escala, {outs[0]}; {outs[1]}.\nFonte: tabela_modelos_auditoria.csv e ic_modelos.csv"
              ".", top=0.84, bottom=0.11)
        fig.subplots_adjust(left=0.215, right=0.98, wspace=0.08)
        save(fig, name)
        src(name, TAB, *IC_FILES.values())
    return gain


# ------------------------------------------------------------------------------------------------ fig 3
def fig3_decomposicao():
    rows = read_csv(R / "revisao/analise/ablacao/ablacao_contrastes.csv")
    get = {(r["cond"], r["label"]): r for r in rows if r["metric"] == "sp_max"}
    labs = {"gap": "Lacuna do artigo: DeepNN + Regul. − Baseline"}
    A = [l for l in {r["label"] for r in rows} if l.startswith("Caminho A")]
    B = [l for l in {r["label"] for r in rows} if l.startswith("Caminho B")]
    A.sort(), B.sort()
    names = ["normalizar a rede rasa (BN)", "profundidade (com BN)", "dropout + L2 (com BN)"]
    colors = SERIES
    fig, ax = plt.subplots(figsize=(W, H))
    shares = {n: [] for n in names}
    for y, c in enumerate(CONDS):
        gap = 100 * float(get[(c, labs["gap"])]["delta"])
        left = 0.0
        for k, (lab, nm) in enumerate(zip(A, names)):
            d = 100 * float(get[(c, lab)]["delta"])
            shares[nm].append(d / gap)
            ax.barh(y, d, left=left, color=colors[k], height=0.56, edgecolor=SURFACE, linewidth=2)
            if abs(d) / gap >= 0.1:
                ax.text(left + d / 2, y, f"{d / gap:.0%}".replace("%", " %"), ha="center", va="center",
                        color="#ffffff", fontsize=14, fontweight="bold")
            left += d
        ax.plot([gap, gap], [y - 0.36, y + 0.36], color=TEXT, lw=2.5)
        ax.annotate(f"+{br(gap, 2)}", (gap, y), xytext=(8, 0), textcoords="offset points", va="center",
                    fontsize=14, fontweight="bold")
    ax.set_yticks(range(4), list(CONDS.values()), fontsize=14)
    ax.set_ylim(3.6, -0.6)
    ax.xaxis.set_major_formatter(COMMA)
    ax.set_xlabel("pontos de SP máximo no teste (configuração fixa, 15 modelos)")
    ax.set_xlim(-0.1, 5.2)
    h = [Line2D([], [], color=colors[k], lw=10, label=n) for k, n in enumerate(names)]
    h.append(Line2D([], [], color=TEXT, lw=2.5, label="diferença total (fixa)"))
    fig.legend(handles=h, loc="upper left", ncol=4, bbox_to_anchor=(0.005, LEG_Y_SUB), fontsize=13,
               handlelength=1.5)
    nA = shares[names[0]]
    dA = shares[names[1]]
    rA = shares[names[2]]
    gapsB = [100 * float(get[(c, labs["gap"])]["delta"]) for c in CONDS]
    depB = [100 * float(get[(c, B[0])]["delta"]) / g for c, g in zip(CONDS, gapsB)]
    bnB = [100 * float(get[(c, B[1])]["delta"]) / g for c, g in zip(CONDS, gapsB)]
    pc = lambda v: f"{max(min(v), 0):.0%}–{max(v):.0%}".replace("%", "") + " %"  # noqa: E731
    title = f"Na configuração fixa, normalizar a rede rasa explica {pc(nA)} da vantagem"
    sub = f"a profundidade explica {pc(dA)}; dropout + L2, {pc(rA)} (caminho A; a divisão depende da ordem)"
    note = (f"Caminho A: Baseline → Baseline + BN → DeepNN + BN → DeepNN + Regul. Se a profundidade entra primeiro "
            f"(caminho B: Baseline → DeepNN → DeepNN + BN), ela explica {pc(depB)} e o BatchNorm na DeepNN "
            f"{pc(bnB)}.\nFonte: revisao/analise/ablacao/ablacao_contrastes.csv. Rótulos: fração "
            "da diferença total; segmentos abaixo de 10 % sem rótulo.")
    frame(fig, title, note, top=0.8, bottom=0.17, subtitle=sub)
    fig.subplots_adjust(left=0.2, right=0.96)
    save(fig, "fig3_decomposicao")
    src("fig3_decomposicao", R / "revisao/analise/ablacao/ablacao_contrastes.csv")
    assert B[0].startswith("Caminho B, 1") and "profundidade" in B[0] and "BN" in B[1]


# ------------------------------------------------------------------------------------------------ fig 4
ORDEM_FINAL = ["Baseline (fixa)¹", "Regressão logística", "Baseline (ajustado)", "Baseline (tese)²",
               "Baseline + BN (ajustado)", "Gradient boosting"]   # ajustes finais (15/12): vantagem encolhe de cima para baixo


def fig4_vantagem(digits=2, name="fig4_vantagem_encolhe", order=None):
    """Rótulos com ``digits`` casas (2 = Tabela IV do artigo), fora da barra de IC, para não cruzar a linha do zero.
    ``order``: lista de rótulos na ordem das linhas, de cima para baixo (None = ordem original)."""
    abl = {(r["cond"], r["label"]): r for r in read_csv(R / "revisao/analise/ablacao/ablacao_contrastes.csv")
           if r["metric"] == "sp_max"}
    g2 = {(r["cond"], r["A"], r["B"]): r for r in read_csv(R / "revisao/analise/grid2/grid2_comparacoes.csv")
          if r["metric"] == "sp_max"}
    eda = {(r["cond"], r["A"], r["B"]): r for r in read_csv(R / "eda/analise/comparacoes.csv")}
    tese = {(r["cond"], r["A"], r["B"]): r for r in read_csv(R / "auditoria/analise/tese_comparacoes.csv")}
    aud = {(r["cond"], r["A"], r["B"]): r for r in read_csv(R / "auditoria/analise/comparacoes.csv")}
    comps = [
        ("Baseline (fixa)¹", lambda c: abl[(c, "Lacuna do artigo: DeepNN + Regul. − Baseline")]),
        ("Baseline (ajustado)", lambda c: g2[(c, "deep_reg:regra", "baseline:regra")]),
        ("Baseline + BN (ajustado)", lambda c: g2[(c, "deep_reg:regra", "baseline_bn:regra")]),
        ("Regressão logística", lambda c: eda[(c, "deep_reg_ajustada", "logreg")]),
        ("Baseline (tese)²", lambda c: tese[(c, "deep_reg_tese", "baseline_tese")]),
        ("Gradient boosting", lambda c: aud[(c, "deep_reg_ajustada", "hgb")]),
    ]
    if order is not None:
        comps = sorted(comps, key=lambda c: order.index(c[0]))
    fig, axes = plt.subplots(1, 4, figsize=(W, H), sharey=True)
    neg_sig = 0
    for ax, c in zip(axes, CONDS):
        for y, (lab, f) in enumerate(comps):
            r = f(c)
            d, lo, hi = (100 * float(r[k]) for k in ("delta", "ci_lo", "ci_hi"))
            sig = float(r["p_t_holm"]) < 0.05 and float(r["p_boot_holm"]) < 0.05
            neg_sig += lab == "Gradient boosting" and sig and d < 0
            color = SERIES[2] if lab == "Gradient boosting" else (SERIES[0] if lab.startswith("Baseline") else REF)
            ax.plot([lo, hi], [y, y], color=color, lw=2.2, zorder=1)
            ax.plot([d], [y], "o", ms=12, color=color, mfc=color if sig else SURFACE, mew=2.2, zorder=3)
            txt = ("+" if d >= 0 else "") + br(d, digits)
            ax.annotate(txt, (hi, y) if d >= 0 else (lo, y), xytext=(6 if d >= 0 else -6, 0),
                        textcoords="offset points", ha="left" if d >= 0 else "right", va="center", fontsize=12.5)
        ax.axvline(0, color=MUTED, lw=1.2)
        ax.set_title(CONDS[c], fontsize=14)
        ax.xaxis.set_major_formatter(COMMA)
        ax.set_xlim(-4.4, 7.4)
    axes[0].set_yticks(range(len(comps)), [c[0] for c in comps], fontsize=14)
    axes[0].set_ylim(len(comps) - 0.4, -0.7)
    xl = fig.supxlabel("DeepNN + Regul. − referência (pontos de SP máximo no teste)", fontsize=14, color=MUTED,
                       y=0.13)
    h = [Line2D([], [], marker="o", ls="none", ms=11, color=MUTED, label="significativo nos dois testes (Holm)"),
         Line2D([], [], marker="o", ls="none", ms=11, color=MUTED, mfc=SURFACE, mew=2,
                label="não significativo em pelo menos um"),
         Line2D([], [], color=MUTED, lw=2.2, label="IC 95 % (bootstrap por evento)"),
         Line2D([], [], color=SERIES[0], lw=6, label="variantes do Baseline"),
         Line2D([], [], color=REF, lw=6, label="regressão logística"),
         Line2D([], [], color=SERIES[2], lw=6, label="gradient boosting")]
    fig.legend(handles=h, loc="upper left", ncol=3, bbox_to_anchor=(0.005, LEG_Y_SUB), fontsize=12.5)
    title = "A vantagem da rede profunda encolhe conforme a referência melhora"
    sub = f"contra o gradient boosting, a diferença fica negativa e significativa em {neg_sig} das 4 condições"
    note = ("Δ > 0: a rede é melhor; Δ < 0: a referência é melhor. Rede na mesma configuração da referência: "
            "¹ fixa; ² treino da tese. Nas demais linhas, DeepNN + Regul. ajustada (grid, rodada 2); "
            "Baseline + BN = rede rasa com normalização em lote, ajustada. 15 modelos. Testes: t pareado corrigido (Nadeau–Bengio) e bootstrap por evento, Holm na "
            "família de cada arquivo.\nFontes: ablacao_contrastes.csv, grid2_comparacoes.csv, "
            "eda/analise/comparacoes.csv, auditoria/analise/tese_comparacoes.csv e comparacoes.csv"
            ".")
    frame(fig, title, note, top=0.72, bottom=0.2, subtitle=sub)
    fig.subplots_adjust(left=0.2, right=0.99, wspace=0.1)
    xl.set_y(max(fig.subplotpars.bottom - 0.085, 0.02))
    save(fig, name)
    src(name, R / "revisao/analise/ablacao/ablacao_contrastes.csv",
        R / "revisao/analise/grid2/grid2_comparacoes.csv", R / "eda/analise/comparacoes.csv",
        R / "auditoria/analise/tese_comparacoes.csv", R / "auditoria/analise/comparacoes.csv")
    return neg_sig


# ------------------------------------------------------------------------------------------------ fig 5
def roc(y, s):
    """ROC empírica com notas empatadas agrupadas (só limiares onde a nota muda)."""
    order = np.argsort(-s, kind="mergesort")
    s, y = s[order], y[order]
    cut = np.r_[np.flatnonzero(np.diff(s)), len(s) - 1]
    tp, fp = np.cumsum(y)[cut], np.cumsum(1 - y)[cut]
    return np.r_[0, fp / fp[-1]], np.r_[0, tp / tp[-1]]


def sp(pd, pf):
    return np.sqrt(np.sqrt(pd * (1 - pf)) * (pd + 1 - pf) / 2)


def fig5_roc():
    path = Path("results/mu0/scores.npz")
    z = np.load(path)
    y = z["y_test"].astype(float)
    grid = np.linspace(0, 1, 2001)
    curves, best = [], []
    for k in range(5):
        pf, pd = roc(y, z[f"baseline_fold{k}"])
        curves.append(np.interp(grid, pf, pd))
        v = sp(pd, pf)
        best.append((pf[v.argmax()], pd[v.argmax()], v.max()))
    tab = {r["model"]: r for r in read_csv("results/mu0/table.csv") if r["split"] == "test"}["baseline"]
    pair = lambda k: tuple(100 * float(x) for x in tab[k].split("±"))  # noqa: E731
    spmax = pair("sp_max")
    fig, ax = plt.subplots(figsize=(W, H))
    ax.grid(True, axis="both")
    PF, PD = np.meshgrid(np.linspace(0, 0.3, 300), np.linspace(0.8, 1, 300))
    # SP de cada ponto pela fórmula, a partir do P_D e do P_F médios mostrados na figura (a table.csv guarda a média
    # dos SP de cada fold: 0,91955 no Tight, que arredondaria para 91,95 e não bate com P_D e P_F mostrados)
    spf = {op: 100 * sp(pair(f"{op}_pd")[0] / 100, pair(f"{op}_pf")[0] / 100) for op in ("tight", "medium", "loose")}
    tight_sp = spf["tight"]
    cs = ax.contour(100 * PF, 100 * PD, 100 * sp(PD, PF), levels=[tight_sp, spmax[0]], colors=[MUTED],
                    linestyles=":", linewidths=1.3)
    ax.clabel(cs, fmt=lambda v: f"SP = {br(v)} %", fontsize=11.5, inline_spacing=4)
    for c in curves:
        ax.plot(100 * grid, 100 * c, color=SERIES[0], lw=1, alpha=0.35)
    ax.plot(100 * grid, 100 * np.mean(curves, 0), color=SERIES[0], lw=2.5, label="curva ROC (média dos 5 folds)")
    bp = np.array(best)
    ax.plot(100 * bp[:, 0].mean(), 100 * bp[:, 1].mean(), "*", ms=22, color=SERIES[1], mec=SURFACE, mew=1.5,
            zorder=5, label=f"SP máximo (limiar escolhido no teste): {br(spmax[0])} ± {br(spmax[1])} %")
    for op, lab in (("tight", "Tight"), ("medium", "Medium"), ("loose", "Loose")):
        (pdm, pds), (pfm, pfs), spm = pair(f"{op}_pd"), pair(f"{op}_pf"), spf[op]
        ax.errorbar(pfm, pdm, xerr=pfs, yerr=pds, fmt="o", ms=11, color=TEXT, mfc=SURFACE, mew=2.2, elinewidth=1.5,
                    zorder=4)
        ax.annotate(f"{lab}: P_D {br(pdm, 2)} %, P_F {br(pfm, 2)} %\nSP nesse ponto {br(spm, 2)} %", (pfm, pdm),
                    xytext=(16, -30 if op != "loose" else -38), textcoords="offset points", fontsize=12.5)
    ax.set_xlim(0, 30)
    ax.set_ylim(80, 100.5)
    ax.set_xlabel("P_F: jatos aceitos (%)")
    ax.set_ylabel("P_D: elétrons aceitos (%)")
    ax.tick_params(axis="y", colors=MUTED)
    ax.xaxis.set_major_formatter(COMMA)
    ax.legend(loc="lower right", fontsize=13)
    title = f"O SP máximo ({br(spmax[0])} %) é o melhor ponto da curva; o Tight entrega {br(tight_sp)} %"
    sub = "duas figuras de mérito: a separação possível e o que o limiar escolhido na validação entrega"
    note = ("Baseline, configuração do artigo, µ = 0 sem corte, teste (2324 clusters). Pontos Tight/Medium/Loose: "
            "limiar calibrado na validação de cada fold para P_D = 90/95/99 %, média ± desvio dos 5 folds "
            "(results/mu0/table.csv).\nSP = √(√(P_D(1−P_F))·(P_D + 1 − P_F)/2), tese Eq. 3.4. Pontilhado: curvas de SP "
            "constante. Fonte das notas: results/mu0/scores.npz (sha256 em fontes.md).")
    frame(fig, title, note, top=0.86, bottom=0.18, subtitle=sub)
    fig.subplots_adjust(left=0.08, right=0.98)
    save(fig, "fig5_roc_pontos")
    src("fig5_roc_pontos", path, "results/mu0/table.csv")
    return spmax, spf, {op: 100 * float(tab[f"{op}_sp"].split("±")[0]) for op in spf}


# ------------------------------------------------------------------------------------------------ fig 6
def fig6_pd300():
    tab = model_table()
    models = [("Baseline (fixa)", "Baseline (artigo)"), ("DeepNN + Regul. (fixa)", "DeepNN + Regul. (artigo)"),
              ("Regressão logística", "Regressão logística"), ("Baseline (ajustado)", "Baseline (ajustado)"),
              ("DeepNN + Regul. (ajustada)", "DeepNN + Regul. (ajustada)"),
              ("Baseline (protocolo da tese)", "Baseline (tese)"),
              ("DeepNN + Regul. (protocolo da tese)", "DeepNN + Regul. (tese)"),
              ("Gradient boosting (100 anéis)", "Gradient boosting")]
    ops = [("tight", "Tight (alvo 90 %)", 90), ("medium", "Medium (alvo 95 %)", 95), ("loose", "Loose (alvo 99 %)", 99)]
    fig, axes = plt.subplots(1, 3, figsize=(W, H), sharey=True)
    ranges = {}
    for ax, (op, lab, target) in zip(axes, ops):
        allv = []
        for y, (key, _) in enumerate(models):
            for k, c in enumerate(("mu250_300", "mu250_300_l0")):
                v = 100 * float(tab[(c, key)][f"{op}_pd"])
                allv.append(v)
                ax.plot([v], [y + (k - 0.5) * 0.22], "o", ms=11, color=SERIES[k], mec=SURFACE, mew=1.5)
            v0 = 100 * float(tab[("mu0", key)][f"{op}_pd"])
            ax.plot([v0], [y], "|", ms=16, mew=2.5, color=MUTED)
        ranges[op] = (min(allv), max(allv))
        ax.axvline(target, color=TEXT, lw=1.8, ls="--")
        ax.set_title(lab, fontsize=15)
        ax.set_xlim(target - 9 if op != "loose" else target - 3.5, target + 1.5 if op != "loose" else target + 1.2)
        ax.xaxis.set_major_formatter(COMMA)
    axes[0].set_yticks(range(len(models)), [m[1] for m in models], fontsize=13.5)
    axes[0].set_ylim(len(models) - 0.5, -0.5)
    fig.supxlabel("P_D no teste em ⟨µ⟩ = 300 com o limiar calibrado na validação em ⟨µ⟩ = 250 (%)", fontsize=14,
                  color=MUTED, y=0.1)
    h = [Line2D([], [], marker="o", ls="none", ms=11, color=SERIES[0], label="250 → 300, sem corte"),
         Line2D([], [], marker="o", ls="none", ms=11, color=SERIES[1], label="250 → 300, corte 2σ"),
         Line2D([], [], marker="|", ls="none", ms=16, mew=2.5, color=MUTED, label="µ = 0 (teste no mesmo µ), sem corte"),
         Line2D([], [], color=TEXT, lw=1.8, ls="--", label="alvo")]
    fig.legend(handles=h, loc="upper left", ncol=4, bbox_to_anchor=(0.005, LEG_Y_SUB), fontsize=12.5)
    lo, hi = ranges["tight"]
    title = f"Em 300, os limiares do ensaio (250) entregam menos elétrons que o alvo"
    sub = f"Tight dá {br(lo)}–{br(hi)} % em vez de 90 %, em todos os modelos e configurações"
    note = ("Média dos 15 modelos (validação cruzada 3 × 5); artigo = configuração fixa retreinada na ablação. "
            "Em µ = 0 o P_D fica perto do alvo. Fonte: auditoria/analise/tabela_modelos_auditoria.csv.")
    frame(fig, title, note, top=0.79, bottom=0.2, subtitle=sub)
    fig.subplots_adjust(left=0.215, right=0.98, wspace=0.12)
    save(fig, "fig6_pd_300_alvo")
    src("fig6_pd_300_alvo", TAB)
    return ranges


# ------------------------------------------------------------------------------------------------ versões para slide
def npz(cond):
    p = Path(f"results/eda/{cond}/exploracao.npz")
    return p, np.load(p)


def slide12_correlacao():
    p, z = npz("mu0")
    cmap = LinearSegmentedColormap.from_list("div", [SERIES[0], GRID, SERIES[1]])
    fig, axes = plt.subplots(1, 2, figsize=(W, H))
    em20 = 72
    means = []
    for ax, (key, lab) in zip(axes, (("corr_sem_normalizar_todos", "Anéis sem normalizar (GeV)"),
                                     ("corr_normalizados_todos", "Anéis normalizados (÷ Σ|r|)"))):
        C = z[key]
        means.append(np.delete(C[em20], em20).mean())
        im = ax.imshow(C, cmap=cmap, vmin=-0.5, vmax=0.5, interpolation="nearest")
        ax.grid(False)
        layer_axis(ax, "x")
        layer_axis(ax, "y")
        ax.tick_params(axis="x", rotation=90)
        ax.add_patch(Rectangle((-0.5, em20 - 0.5), 100, 1, fill=False, ec=TEXT, lw=1.6))
        ax.set_title(f"{lab}\nEM2.0 × demais: média {br(means[-1], 2)}", fontsize=15)
    title = f"Dividir pela soma cria correlação negativa: EM2.0 × demais, de {br(means[0], 2)} a {br(means[1], 2)}"
    frame(fig, title, "Desenvolvimento, µ = 0 sem corte, elétrons e jatos juntos. Retângulo: a linha do anel EM2.0 "
          "(o de maior fração de energia). É o efeito dos dados composicionais (Pearson, 1897; Aitchison, 1986).\n"
          "Fonte: results/eda/mu0/exploracao.npz (original: fig_correlacao_mu0.png).",
          top=0.86, bottom=0.12)
    fig.subplots_adjust(left=0.06, right=0.86, wspace=0.25)
    pos = axes[1].get_position()
    cax = fig.add_axes([pos.x1 + 0.035, pos.y0, 0.012, pos.height])
    cb = fig.colorbar(im, cax=cax, extend="both")
    cb.set_label("correlação de Pearson (escala cortada em ±0,5)", color=MUTED)
    cb.ax.yaxis.set_major_formatter(COMMA)
    save(fig, "slide12_correlacao")
    src("slide12_correlacao", p)


def slide12_informacao_mutua():
    fig, axes = plt.subplots(2, 1, figsize=(W, H), sharex=True)
    tops, allnames = {}, {}
    paths = []
    for ax, c in zip(axes, ("mu0", "mu250_300")):
        p, z = npz(c)
        paths.append(p)
        mi = z["mi"]
        ax.bar(np.arange(100), mi, color=SERIES[0], width=0.8)
        layer_axis(ax, "x")
        ax.grid(True, axis="y")
        ax.set_ylabel("informação\nmútua (nats)")
        ax.yaxis.set_major_formatter(COMMA)
        ax.tick_params(axis="y", colors=MUTED)
        order = np.argsort(-mi)[:3]
        tops[c] = order
        names = []
        for i in order:
            lay = next(n for n, a, b in LAYERS if a <= i < b)
            start = next(a for n, a, b in LAYERS if a <= i < b)
            names.append(f"{lay}.{i - start}")
            ax.bar([i], [mi[i]], color=SERIES[1], width=0.8)
        allnames[c] = names
        ax.set_title(f"{CONDS[c]}: os 3 maiores são {', '.join(names)}", fontsize=15)
        ax.set_ylim(0, mi.max() * 1.22)
    title = (f"Mais informativos: {', '.join(allnames['mu0'])} (µ = 0); "
             f"{', '.join(allnames['mu250_300'])} (250 → 300)")
    frame(fig, title, "Informação mútua por k vizinhos (k = 3; Kraskov et al., 2004; Ross, 2014), só no "
          "desenvolvimento, sem corte. Ela descreve cada anel sozinho; não diz o P_D e o P_F de um classificador.\n"
          "Fonte: results/eda/{mu0,mu250_300}/exploracao.npz (original: fig_rotulo.png).",
          top=0.86, bottom=0.17)
    fig.subplots_adjust(left=0.1, right=0.98, hspace=0.35)
    save(fig, "slide12_informacao_mutua")
    src("slide12_informacao_mutua", *paths)
    return tops


def slide13_pca():
    p, z = npz("mu0")
    ej = json.load(open(R / "eda/mu0/exploracao.json"))
    fig, axes = plt.subplots(1, 2, figsize=(W, H))
    labels = {"z0": ("anéis normalizados", SERIES[0]), "z1": ("normalizados + z-score", SERIES[1])}
    k = np.arange(1, 101)
    for key, (lab, col) in labels.items():
        axes[0].plot(k, 100 * z[f"pca_cum_{key}"].mean(0), color=col, lw=2.6, label=lab)
    axes[0].set_xscale("log")
    axes[0].set_xlabel("nº de componentes (log)")
    axes[0].set_ylabel("variância explicada acumulada (%)")
    axes[0].set_title("Quanto da variância as k primeiras guardam")
    axes[0].grid(True, axis="both")
    axes[0].tick_params(axis="y", colors=MUTED)
    lr = {}
    for r in ej["pca_lr"]:
        lr.setdefault((r["standardize"], r["k"]), []).append(r)
    res = {}
    for std, key in ((False, "z0"), (True, "z1")):
        ks = sorted(kk for s, kk in lr if s == std)
        v = [100 * np.mean([r["sp_val"] for r in lr[(std, kk)]]) for kk in ks]
        ve = [100 * np.mean([r["var_explained"] for r in lr[(std, kk)]]) for kk in ks]
        res[key] = (ks, v, ve)
        axes[1].plot(ks, v, "o-", color=labels[key][1], lw=2.6, ms=9, label=labels[key][0])
    for key, xy in (("z0", (16, 4)), ("z1", (16, -46))):
        ks, v, ve = res[key]
        axes[1].annotate(f"PC1: {br(ve[0], 0)} % da variância\nSP {br(v[0])} %", (ks[0], v[0]), xytext=xy,
                         textcoords="offset points", fontsize=12.5, color=TEXT)
    axes[1].set_xscale("log")
    axes[1].set_xlabel("k primeiras componentes (log)")
    axes[1].set_ylabel("SP máximo de validação (%)")
    axes[1].set_title("Regressão logística sobre as k primeiras")
    axes[1].grid(True, axis="both")
    axes[1].tick_params(axis="y", colors=MUTED)
    for ax in axes:
        ax.xaxis.set_major_formatter(COMMA)
        ax.yaxis.set_major_formatter(COMMA)
    axes[0].legend(loc="lower right", fontsize=13)
    (k0, v0, ve0), (k1, v1, ve1) = res["z0"], res["z1"]
    title = f"Variância não é separação: a PC1 guarda {br(ve0[0], 0)} % da variância e dá SP {br(v0[0], 0)} %"
    sub = f"com z-score, a PC1 guarda {br(ve1[0], 0)} % e dá {br(v1[0])} % (SP de validação da regressão logística)"
    frame(fig, title, "µ = 0 sem corte; PCA ajustada no treino de cada fold; média dos 5 folds (repetição 0); SP na "
          "validação, nunca no teste. A PCA não usa o rótulo (Jolliffe, 1982, 2002).\nFonte: results/eda/mu0/"
          "exploracao.npz e relatorio/resultados/eda/mu0/exploracao.json (original: fig_pca.png).",
          top=0.82, bottom=0.2, subtitle=sub)
    fig.subplots_adjust(left=0.07, right=0.98, wspace=0.22)
    save(fig, "slide13_pca")
    src("slide13_pca", p, R / "eda/mu0/exploracao.json")
    return res


def slide13_pc1_pc2():
    p, z = npz("mu0")
    Z, y, evr = z["scatter_z0_Z"], z["scatter_z0_y"], z["scatter_z0_evr"]
    fig, ax = plt.subplots(figsize=(W, H))
    ax.grid(True, axis="both")
    for cls, lab, col in ((0, "jatos", SERIES[1]), (1, "elétrons", SERIES[0])):
        m = y == cls
        ax.scatter(Z[m, 0], Z[m, 1], s=14, color=col, alpha=0.45, lw=0, label=f"{lab} ({m.sum()})")
    sep = [abs(Z[y == 1, j].mean() - Z[y == 0, j].mean()) / Z[:, j].std() for j in (0, 1)]
    ax.set_xlabel(f"PC1 ({br(100 * evr[0], 0)} % da variância)")
    ax.set_ylabel(f"PC2 ({br(100 * evr[1], 0)} % da variância)")
    ax.tick_params(axis="y", colors=MUTED)
    ax.xaxis.set_major_formatter(COMMA)
    ax.yaxis.set_major_formatter(COMMA)
    ax.legend(loc="upper right", fontsize=14, markerscale=2.5)
    if sep[1] > sep[0]:
        title = "As classes se separam mais na PC2 do que na PC1, a direção de maior variância"
    else:
        title = "Projeção nas duas primeiras componentes principais (µ = 0)"
    frame(fig, title, f"µ = 0 sem corte, anéis normalizados, PCA ajustada no treino (fold 0); amostra de {len(y)} "
          f"clusters. Distância entre as médias das classes ÷ desvio da componente: PC1 {br(sep[0], 2)}, PC2 {br(sep[1], 2)}.\n"
          "Fonte: results/eda/mu0/exploracao.npz (original: fig_pc1_pc2.png).", top=0.9, bottom=0.17)
    fig.subplots_adjust(left=0.08, right=0.98)
    save(fig, "slide13_pc1_pc2")
    src("slide13_pc1_pc2", p)
    return sep


def slide14_zeros():
    fig, axes = plt.subplots(2, 1, figsize=(W, H), sharex=True)
    paths, means = [], {}
    for ax, c in zip(axes, ("mu0", "mu0_l0")):
        p, z = npz(c)
        paths.append(p)
        for cls, lab, col in (("eletrons", "elétrons", SERIES[0]), ("jatos", "jatos", SERIES[1])):
            v = 100 * z[f"stats_{cls}_zero_frac"]
            means[(c, cls)] = v.mean()
            ax.plot(np.arange(100), v, color=col, lw=2.2, label=lab)
        layer_axis(ax, "x")
        ax.grid(True, axis="y")
        ax.set_ylim(-2, 102)
        ax.set_ylabel("anéis exatamente\nzero (%)")
        ax.tick_params(axis="y", colors=MUTED)
        ax.set_title(f"{CONDS[c]}: média {br(means[(c, 'eletrons')], 0)} % (elétrons) × "
                     f"{br(means[(c, 'jatos')], 0)} % (jatos)", fontsize=15)
    axes[0].legend(loc="upper right", fontsize=13, ncol=2)
    title = "Sem corte, os zeros são iguais nas classes; com corte 2σ, eles separam as classes"
    frame(fig, title, "Desenvolvimento, µ = 0, fração de clusters com o anel exatamente zero. Sem corte, um anel só é "
          "zero se não tiver célula (depende de η). A auditoria separa as duas origens por camada.\n"
          "Fonte: results/eda/{mu0,mu0_l0}/exploracao.npz (original: fig_variancia_zeros.png).",
          top=0.86, bottom=0.13)
    fig.subplots_adjust(left=0.1, right=0.98, hspace=0.35)
    save(fig, "slide14_zeros")
    src("slide14_zeros", *paths)
    return means


def slide17_grid_baseline():
    base = R / "revisao/grid_r2/mu250_300"
    rows = [r for r in read_csv(base / "grid.csv") if r["model"] == "baseline"]
    best = json.load(open(base / "best.json"))["models"]["baseline"]
    for r in rows:
        r["m"], r["s"] = 100 * float(r["sp_val_mean"]), 100 * float(r["sp_val_sd"])
    rows.sort(key=lambda r: -r["m"])
    fixed_rank = next(i for i, r in enumerate(rows) if r["is_fixed"] == "True")
    fig, ax = plt.subplots(figsize=(W, H))
    thr = 100 * best["threshold"]
    ax.axvspan(thr, rows[0]["m"] + 0.15, color=GRID, alpha=0.6, lw=0)
    for y, r in enumerate(rows):
        chosen = r["combo"] == best["combo"]
        fixed = r["is_fixed"] == "True"
        col = SERIES[1] if chosen else (TEXT if fixed else SERIES[0])
        ax.plot([r["m"] - r["s"], r["m"] + r["s"]], [y, y], color=col, lw=2, alpha=0.7)
        ax.plot([r["m"]], [y], "o", ms=10, color=col, mfc=col if not fixed else SURFACE, mew=2.2)
        hp = (r["combo"].replace("hidden=5 ", "").replace("lr=", "lr ").replace("batch=", "· lote ")
              .replace(".", ","))
        tag = "  ← escolhida (regra do 1 EP)" if chosen else ("  ← configuração do artigo" if fixed else "")
        ax.text(rows[0]["m"] + 2.1, y, hp + tag, va="center", fontsize=12.5, color=col if (chosen or fixed) else TEXT)
    ax.set_yticks([])
    ax.set_ylim(len(rows) - 0.5, -0.8)
    ax.set_xlim(min(r["m"] - r["s"] for r in rows) - 0.3, rows[0]["m"] + 7.5)
    ax.xaxis.set_major_formatter(COMMA)
    ax.set_xlabel("SP máximo de validação, fase 1 (%): média ± desvio dos 5 folds")
    ax.text(rows[0]["m"] + 0.25, 12.5, "← faixa de empate\n(1 erro-padrão\nda melhor)", fontsize=12,
            color=MUTED, va="center", ha="left")
    title = f"Grid do Baseline (250 → 300): a configuração do artigo fica em {fixed_rank + 1}º de {len(rows)}"
    sub = "a escolhida está na borda do grid (lr = 10⁻²): taxas maiores não foram testadas"
    frame(fig, title, "Só validação (o teste não entra na fase 1). Rodada 2: lr de 3·10⁻⁴ a 10⁻² × lote de 64 a 1024; "
          "arquitetura fixa 100 → 5 → 1. Na regra, entre os empatados vence a de menos parâmetros; aqui todos têm 511, "
          "então vence a maior média.\nFonte: relatorio/resultados/revisao/grid_r2/mu250_300/grid.csv e best.json "
          "(original: fig_grid2_mu250_300.png).", top=0.86, bottom=0.15, subtitle=sub)
    fig.subplots_adjust(left=0.04, right=0.98)
    save(fig, "slide17_grid_baseline")
    src("slide17_grid_baseline", base / "grid.csv", base / "best.json")
    assert "lr=0.01" in best["combo"]
    return fixed_rank + 1, len(rows)


def stop_epoch(val_sp, patience=25):
    best, wait = -1.0, 0
    for e, v in enumerate(val_sp):
        if v > best + 1e-5:
            best, wait = v, 0
        else:
            wait += 1
            if wait >= patience:
                return e + 1
    return len(val_sp)


def slide28_curvas():
    path = R / "revisao/curvas/mu250_300/final.json"
    final = json.load(open(path))
    fig, axes = plt.subplots(1, 2, figsize=(W, H), sharey=True)
    out = {}
    for ax, (m, lab) in zip(axes, (("baseline", "Baseline (5 neurônios)"), ("deep_reg", "DeepNN + Regul."))):
        cv = [f["inits"][0]["curve"] for f in final[m]]
        tr = np.array([c["train_loss"] for c in cv]).mean(0)
        va = np.array([c["val_loss"] for c in cv]).mean(0)
        st = np.mean([stop_epoch(c["val_sp"]) for c in cv])
        ep = np.arange(1, len(tr) + 1)
        ax.plot(ep, tr, color=SERIES[0], lw=2.6, label="treino")
        ax.plot(ep, va, color=SERIES[1], lw=2.6, ls="--", label="validação")
        ax.axvline(st, color=MUTED, lw=1.4, ls=":")
        ax.text(st + 4, 0.97, f"parada com paciência 25\n(época {st:.0f})", transform=ax.get_xaxis_transform(),
                fontsize=12, color=MUTED, va="top")
        ax.set_title(lab)
        ax.set_xlabel("época")
        ax.grid(True, axis="both")
        out[m] = (va.min(), int(va.argmin()) + 1, va[-1])
    axes[0].set_ylabel("perda (BCE com peso de classe)")
    axes[0].tick_params(axis="y", colors=MUTED)
    for ax in axes:
        ax.yaxis.set_major_formatter(COMMA)
    axes[0].legend(loc="upper right", fontsize=13, bbox_to_anchor=(1, 0.8))
    d = out["deep_reg"]
    b = out["baseline"]
    title = "Sem parada, a rede profunda decora; o baseline ainda aprende na época 300"
    sub = (f"perda de validação: DeepNN + Regul. {br(d[0], 2)} (época {d[1]}) → {br(d[2], 2)} (época 300); "
           f"Baseline {br(b[2], 2)} na época 300, ainda caindo")
    frame(fig, title, "250 → 300 sem corte, configuração do artigo, 300 épocas sem parada, média de 5 folds "
          "(1 inicialização). Linha pontilhada: onde a paciência 25 do protocolo pararia.\n"
          "Fonte: relatorio/resultados/revisao/curvas/mu250_300/final.json (original: "
          "fig_curvas_mu250_300.png).", top=0.84, bottom=0.15, subtitle=sub)
    fig.subplots_adjust(left=0.08, right=0.98, wspace=0.08)
    save(fig, "slide28_curvas")
    src("slide28_curvas", path)
    return out


def slide29_curvas_tese():
    fig, axes = plt.subplots(1, 2, figsize=(W, H), sharey=False)
    models = [("baseline", "Baseline", SERIES[0]), ("baseline_bn", "Baseline + BN", SERIES[2]),
              ("deep_reg", "DeepNN + Regul.", SERIES[1])]
    paths = []
    for ax, c in zip(axes, ("mu0", "mu250_300")):
        p = R / f"revisao/protocolo_tese_curvas/{c}/final.json.gz"
        paths.append(p)
        g = json.load(gzip.open(p))
        for m, lab, col in models:
            v = 100 * np.array([f["inits"][0]["curve"]["val_sp"] for f in g[m]]).mean(0)
            ax.plot(np.arange(1, len(v) + 1), v, color=col, lw=1.8, label=lab)
        ax.axvline(300, color=MUTED, lw=1.4, ls="--")
        ax.text(330, 0.97, "300 épocas\n(limite da fixa)", transform=ax.get_xaxis_transform(), fontsize=12,
                color=MUTED, va="top")
        ax.set_xscale("log")
        ax.set_xlim(1, 5000)
        ax.set_title(CONDS[c] if c == "mu0" else "treino e validação em ⟨µ⟩ = 250, sem corte")
        ax.set_xlabel("época (log)")
        ax.grid(True, axis="both")
        ax.tick_params(axis="y", colors=MUTED)
        ax.xaxis.set_major_formatter(COMMA)
        ax.yaxis.set_major_formatter(COMMA)
        lo = np.percentile(v, 5)
        ax.set_ylim(lo - 3, None)
    axes[0].set_ylabel("SP máximo de validação (%)")
    axes[0].legend(loc="upper left", fontsize=13)
    title = "Tese: o baseline melhora após 300 épocas; a profunda chega cedo ao pico"
    sub = "SP de validação ao longo do treino, sem parada antecipada; tracejado: limite de 300 épocas da configuração fixa"
    frame(fig, title, "Protocolo da tese: até 5000 épocas, Xavier uniforme; curvas com 1 inicialização × 5 folds "
          "(repetição 0), média dos folds. O SP de validação é o da parada; o teste não entra.\nFonte: "
          "relatorio/resultados/revisao/protocolo_tese_curvas/{mu0,mu250_300}/final.json.gz (original: "
          "fig_tese_curvas.png).", top=0.83, bottom=0.15, subtitle=sub)
    fig.subplots_adjust(left=0.08, right=0.98, wspace=0.18)
    save(fig, "slide29_curvas_tese")
    src("slide29_curvas_tese", *paths)


def slide32_eficiencia():
    path = R / "revisao/analise/eficiencia/eficiencia.csv"
    rows = [r for r in read_csv(path) if r["versao"] == "ajustada" and r["cond"] == "mu250_300" and r["var"] == "E_T"
            and r["op"] == "tight" and r["rate"] == "pf"]
    models = sorted({r["model"] for r in rows})
    assert set(models) == {"baseline", "deep_reg"}, models
    bins = sorted({(float(r["lo"]), r["hi"]) for r in rows})
    fig, ax = plt.subplots(figsize=(W, H))
    ratios = {}
    for k, (m, lab) in enumerate((("baseline", "Baseline (ajustado)"), ("deep_reg", "DeepNN + Regul. (ajustada)"))):
        for j, (lo, hi) in enumerate(bins):
            r = next(x for x in rows if x["model"] == m and float(x["lo"]) == lo and x["hi"] == hi)
            v, a, b = (100 * float(r[x]) for x in ("point", "ci_lo", "ci_hi"))
            x = j + (k - 0.5) * 0.25
            ax.plot([x, x], [a, b], color=SERIES[k], lw=2.2)
            ax.plot([x], [v], "o", ms=12, color=SERIES[k], mec=SURFACE, mew=1.5, label=lab if j == 0 else None)
            ax.annotate(br(v), (x, v), xytext=(10, 0), textcoords="offset points", va="center", fontsize=12.5)
            if m == "deep_reg":
                ratios[(lo, hi)] = (float(r["ratio"]), float(r["ratio_lo"]), float(r["ratio_hi"]))
    labels = []
    for lo, hi in bins:
        rt = ratios[(lo, hi)]
        rng = f"{lo:.0f}–{float(hi):.0f} GeV" if hi not in ("inf", "") else f"≥ {lo:.0f} GeV"
        labels.append(f"E_T {rng}\nrazão {br(rt[0], 2)} [{br(rt[1], 2)}; {br(rt[2], 2)}]")
    ax.set_xticks(range(len(bins)), labels, fontsize=13.5)
    ax.grid(True, axis="y")
    ax.grid(False, axis="x")
    ax.set_ylabel("P_F no Tight: jatos aceitos (%)")
    ax.tick_params(axis="y", colors=MUTED)
    ax.yaxis.set_major_formatter(COMMA)
    ax.set_ylim(0, 25)
    ax.legend(loc="upper left", fontsize=13)
    best = min(ratios, key=lambda b: ratios[b][0])
    clear = [b for b in ratios if ratios[b][2] < 1]
    where = (f"E_T ≥ {best[0]:.0f} GeV" if best[1] in ("inf", "") else f"E_T {best[0]:.0f}–{float(best[1]):.0f} GeV")
    tied = [b for b in ratios if ratios[b][1] <= 1 <= ratios[b][2]]
    def nm(b):
        return f"≥ {b[0]:.0f} GeV" if b[1] in ("inf", "") else f"{b[0]:.0f}–{float(b[1]):.0f} GeV"
    title = f"A rede profunda ajustada aceita menos jatos em {len(clear)} de {len(ratios)} faixas de E_T (250 → 300)"
    sub = (f"menor razão em {where} ({br(ratios[best][0], 2)}); "
           + (f"em {', '.join(nm(b) for b in tied)} o IC da razão contém 1 (empate)" if tied else "nenhuma faixa empata"))
    frame(fig, title, f"250 → 300 sem corte, ponto Tight com o limiar da validação, média dos 15 modelos; IC 95 % por "
          f"bootstrap de eventos na faixa. Razão = P_F(DeepNN + Regul.) / P_F(Baseline); IC abaixo de 1 em "
          f"{len(clear)} de {len(ratios)} faixas.\nFonte: relatorio/resultados/revisao/analise/eficiencia/eficiencia.csv "
          "(original: fig_eficiencia_et_ajustada.png).", top=0.85, bottom=0.2, subtitle=sub)
    fig.subplots_adjust(left=0.08, right=0.98)
    save(fig, "slide32_eficiencia")
    src("slide32_eficiencia", path)
    return ratios


# ------------------------------------------------------------------------------------------------ slide 33
GI_RES = R / "revisao/gi_todos/resumo.csv"
GI_MODELS = [("logreg", "Regressão logística", REF, "o"),
             ("deep_reg_ajustada", "DeepNN + Regul. (ajustada)", FAM["deep"], "o"),
             ("deep_reg_tese", "DeepNN + Regul. (tese)", FAM["deep"], "D"),
             ("hgb", "Gradient boosting", FAM["gb"], "o")]
GI_VARS = [("reta", "R_η", -0.22), ("rhad", "R_had", 0.0), ("eratio", "E_ratio", 0.22)]
GI_MK = {"reta": "o", "rhad": "s", "eratio": "^"}


def slide33_gi_todos():
    """Slide 33: t − t do nulo no Tight, mesmo P_D, por modelo e shower shape."""
    rows = [r for r in read_csv(GI_RES) if r["mode"] == "mesmo_pd" and r["op"] == "tight"]
    idx = {(r["cond"], r["model"], r["var"]): r for r in rows}
    fig, axes = plt.subplots(1, 2, figsize=(W, H), sharey=True)
    for ax, cond in zip(axes, ("mu0", "mu250_300")):
        ax.axvline(0, color=MUTED, lw=1.4, zorder=1)
        for i, (m, _, color, _) in enumerate(GI_MODELS):
            for v, _, off in GI_VARS:
                r = idx[(cond, m, v)]
                y = i + off
                mean, lo, hi = float(r["dt_mean"]), float(r["dt_lo"]), float(r["dt_hi"])
                ax.plot([lo, hi], [y, y], color=color, lw=2, solid_capstyle="round", alpha=0.7, zorder=2)
                ax.plot([mean], [y], GI_MK[v], ms=10, color=color, mec=SURFACE, mew=1.5, zorder=3)
        ax.set_title(CONDS[cond])
        ax.set_xlim(-0.3, 0.75)
        ax.xaxis.set_major_formatter(COMMA)
        ax.set_xlabel("t − t do nulo   (mais frouxo →)")
        ax.text(0.015, -0.55, "nulo: Baseline (tese) retreinado", fontsize=11.5, color=MUTED, va="bottom")
    axes[0].set_yticks(range(len(GI_MODELS)), [lab for _, lab, _, _ in GI_MODELS])
    axes[0].set_ylim(-0.65, len(GI_MODELS) - 0.45)
    h = [Line2D([], [], marker=GI_MK[v], ls="none", ms=10, color=MUTED, label=lab) for v, lab, _ in GI_VARS]
    fig.legend(handles=h, loc="upper right", bbox_to_anchor=(0.99, 0.875), ncol=3, fontsize=13)
    frame(fig, "Em µ = 0, quem separa melhor aceita elétrons “mais frouxos” no Tight",
          "Estrada = shower shapes dos elétrons aceitos pelo Baseline (tese) do Tight (t = 0) ao Loose (t = 1), "
          "fold a fold; limiares recalibrados no teste para P_D = 90 % (diagnóstico). Ponto = média dos 15 folds "
          "de t − t do nulo (o Baseline da tese de outro fold); barra = IC 95 % do bootstrap por evento (B = 200). "
          "Fonte: relatorio/resultados/revisao/gi_todos/resumo.csv.",
          subtitle="Com empilhamento (300) os deslocamentos encolhem; 0 = o mesmo que retreinar o Baseline",
          top=0.78)
    fig.subplots_adjust(left=0.235, right=0.985, wspace=0.12)
    save(fig, "slide33_gi_todos")
    src("slide33_gi_todos", GI_RES)


def write_sources(summary):
    lines = ["# Fontes das figuras da apresentação", "",
             "Gerado por `scripts/figuras_apresentacao.py`. Arquivos em `results/` não são versionados (estão na "
             "maquina3); para eles vai o sha256 do arquivo usado. Os demais estão em `relatorio/resultados/`.", ""]
    for name, srcs in SOURCES.items():
        lines += [f"## {name}", "", *[f"- {s}" for s in srcs], ""]
    lines += ["## Números conferidos ao gerar (para os títulos)", "", *[f"- {s}" for s in summary], ""]
    (OUT / "fontes.md").write_text("\n".join(lines))
    print(f"→ {OUT}/fontes.md")


def main():
    summary = []
    fig1_pipeline()
    g = fig2_regua()
    summary.append(f"fig2: ganho do baseline tese − artigo, sem corte: {br(g[0], 2)} e {br(g[1], 2)} pontos")
    fig3_decomposicao()
    n = fig4_vantagem()
    summary.append(f"fig4: DeepNN + Regul. ajustada abaixo do GB, significativo nos dois testes, em {n} de 4 condições")
    spmax, spf, sptab = fig5_roc()
    summary.append(f"fig5: Baseline µ = 0, SP máximo {br(spmax[0], 2)} ± {br(spmax[1], 2)}; SP pela fórmula, a partir "
                   f"de P_D e P_F médios: Tight {br(spf['tight'], 2)}, Medium {br(spf['medium'], 2)}, Loose "
                   f"{br(spf['loose'], 2)} (`table.csv`, média dos SP dos folds: "
                   + " / ".join(br(sptab[op] / 100, 5) for op in ("tight", "medium", "loose")) + ")")
    rg = fig6_pd300()
    summary.append("fig6: P_D em 300 — " + "; ".join(f"{k} {br(a)}–{br(b)} %" for k, (a, b) in rg.items()))
    slide12_correlacao()
    tops = slide12_informacao_mutua()
    summary.append(f"slide12 MI: 3 maiores anéis (índice 0–99) µ = 0 {list(map(int, tops['mu0']))}, "
                   f"250 → 300 {list(map(int, tops['mu250_300']))}")
    res = slide13_pca()
    summary.append(f"slide13 PCA: PC1 normalizados {br(res['z0'][2][0])} % var, SP val {br(res['z0'][1][0])}; z-score "
                   f"{br(res['z1'][2][0])} % var, SP val {br(res['z1'][1][0])}")
    sep = slide13_pc1_pc2()
    summary.append(f"slide13 PC1×PC2: separação PC1 {br(sep[0], 2)}, PC2 {br(sep[1], 2)}")
    zm = slide14_zeros()
    summary.append("slide14 zeros: " + "; ".join(f"{c}/{k} {br(v)} %" for (c, k), v in zm.items()))
    rank = slide17_grid_baseline()
    summary.append(f"slide17: configuração do artigo em {rank[0]}º de {rank[1]} combinações do Baseline (250 → 300)")
    cv = slide28_curvas()
    summary.append("slide28: perda de validação mín (época) → 300: " + "; ".join(
        f"{m} {br(a, 3)} ({b}) → {br(c, 3)}" for m, (a, b, c) in cv.items()))
    slide29_curvas_tese()
    rt = slide32_eficiencia()
    slide33_gi_todos()
    summary.append("slide32: razão P_F por faixa de E_T: " + "; ".join(f"{lo:.0f}–{hi}: {br(r[0], 2)}"
                                                                      for (lo, hi), r in rt.items()))
    write_sources(summary)
    print("\n".join(summary))


# ================================================================================================ revisão técnica
# Figuras novas do deck Beamer (revisão técnica de 15/12). Saem com o prefixo rev_ em OUT, para não
# sobrescrever nenhuma figura original. Só leem resultados versionados (relatorio/resultados/).
TAB = R / "auditoria/analise/tabela_modelos_auditoria.csv"
COND_SLIDE = {"mu0": "µ = 0, sem corte", "mu0_l0": "µ = 0, 2σ", "mu250_300": "250 → 300, sem corte",
              "mu250_300_l0": "250 → 300, 2σ"}


def sp_tab():
    return {(r["cond"], r["model"]): (100 * float(r["sp_test_max"]), 100 * float(r["sp_sd"])) for r in read_csv(TAB)}


def rev_curvas_tese():
    """Fig. 2 do artigo para slide: limite de 300 épocas, melhor época mediana (15 modelos) e o patamar em µ = 0."""
    fig, axes = plt.subplots(1, 2, figsize=(W, H), sharey=False)
    models = [("baseline", "Baseline", SERIES[0]), ("deep_reg", "DeepNN + Regul.", SERIES[1])]
    paths, best = [], {}
    for ax, c in zip(axes, ("mu0", "mu250_300")):
        p = R / f"revisao/protocolo_tese_curvas/{c}/final.json.gz"
        q = R / f"revisao/protocolo_tese/{c}/final.json"
        paths += [p, q]
        g = json.load(gzip.open(p))
        for m, lab, col in models:
            v = 100 * np.array([f["inits"][0]["curve"]["val_sp"] for f in g[m]]).mean(0)
            ax.plot(np.arange(1, len(v) + 1), v, color=col, lw=2, label=lab)
            if m == "baseline":
                vb = v
        fin = json.load(open(q))
        be = float(np.median([f["inits"][f["init"]]["best_epoch"] for f in fin["baseline"]]))
        best[c] = be
        ax.axvline(300, color=MUTED, lw=1.6, ls="--")
        ax.text(310, 0.97, "300 épocas:\nlimite da fixa", transform=ax.get_xaxis_transform(), fontsize=13,
                color=MUTED, va="top")
        ax.axvline(be, color=SERIES[0], lw=1.6, ls=":")
        ax.text(be * 0.93, 0.42, f"melhor época\nmediana do\nBaseline: {be:.0f}", transform=ax.get_xaxis_transform(),
                fontsize=13, color=SERIES[0], va="top", ha="right",
                bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.5))
        if c == "mu0":
            ax.axvspan(50, 150, color=GRID, alpha=0.7, zorder=0)
            ax.text(87, 0.03, "patamar\n(épocas 50–150)", transform=ax.get_xaxis_transform(), fontsize=13,
                    color=TEXT, ha="center", va="bottom")
        ax.set_xscale("log")
        ax.set_xlim(1, 5000)
        ax.set_title(COND_SLIDE[c] if c == "mu0" else "treino e validação em ⟨µ⟩ = 250, sem corte")
        ax.set_xlabel("época (log)")
        ax.grid(True, axis="both")
        ax.tick_params(axis="y", colors=MUTED)
        ax.xaxis.set_major_formatter(COMMA)
        ax.yaxis.set_major_formatter(COMMA)
        ax.set_ylim(np.percentile(vb, 5) - 2, None)
    axes[0].set_ylabel("SP máximo de validação (%)")
    axes[1].legend(loc="lower right", fontsize=14)
    title = "O Baseline não terminou de aprender: o melhor dele vem depois de 2000 épocas"
    sub = "SP de validação no protocolo da tese (até 5000 épocas, sem parada antecipada); maior é melhor"
    note = ("Curvas: 1 inicialização × 5 folds (repetição 0), média dos folds. Melhor época mediana: Baseline da tese, "
            "inicialização escolhida, 15 modelos. Tese (fixa: até 300 épocas, paciência 25).\nFonte: "
            "revisao/protocolo_tese_curvas/{mu0,mu250_300}/final.json.gz e revisao/protocolo_tese/*/final.json"
            ".")
    frame(fig, title, note, top=0.83, bottom=0.15, subtitle=sub)
    fig.subplots_adjust(left=0.08, right=0.98, wspace=0.18)
    save(fig, "rev_curvas_tese")
    src("rev_curvas_tese", *paths)
    return best


def rev_ablacao():
    """A decomposição da ablação (fig3_decomposicao) rotulada como configuração fixa."""
    global save
    orig = save

    def save_as(fig, name):
        orig(fig, "rev_ablacao")
    save = save_as
    try:
        fig3_decomposicao()
    finally:
        save = orig
    SOURCES["rev_ablacao"] = SOURCES.pop("fig3_decomposicao")


def rev_custo():
    """Custo × desempenho: MACs por candidato (log) contra SP máximo no teste, 15 modelos."""
    tab = sp_tab()
    cost = {r["modelo"]: r["macs"] for r in json.load(open(R / "revisao/analise/custo/custo.json"))["rows"]}
    gb_cmp = {"mu0": 5496, "mu250_300": 6702}            # auditoria/analise/custo.md (comparações por candidato)
    pts = [("Baseline (tese), 100-5-1", cost["Baseline (100-5-1)"], "Baseline (protocolo da tese)", SERIES[0]),
           ("DeepNN + Regul. (fixa), 128-64-32", cost["DeepNN + Regul. (128-64-32, BN)"], "DeepNN + Regul. (fixa)",
            SERIES[1]),
           ("DeepNN + Regul. (ajustada), 32-16", cost["rodada 2, deep_reg (100-32-16-1, BN)"],
            "DeepNN + Regul. (ajustada)", SERIES[1])]
    fig, axes = plt.subplots(1, 2, figsize=(W, H), sharex=True)
    for ax, c in zip(axes, ("mu0", "mu250_300")):
        for lab, x, key, col in pts:
            y, sd = tab[(c, key)]
            mk = "s" if "32-16" in lab else "o"
            ax.errorbar([x], [y], yerr=[sd], fmt=mk, ms=12, color=col, mec=SURFACE, mew=1.5, elinewidth=2)
            off, ha, va = {"32-16": ((8, -24), "left", "top"), "128-64-32": ((10, 10), "left", "bottom")}.get(
                lab.rsplit(" ", 1)[-1], ((10, -4), "left", "top"))
            ax.annotate(lab.replace(", ", "\n"), (x, y), xytext=off, textcoords="offset points", fontsize=12.5,
                        va=va, ha=ha)
        y, sd = tab[(c, "Gradient boosting (100 anéis)")]
        ax.errorbar([gb_cmp[c]], [y], yerr=[sd], fmt="D", ms=11, color=SERIES[2], mfc=SURFACE, mew=2, elinewidth=2)
        ax.annotate("Gradient boosting\n(eixo x = comparações\nde árvore, outra unidade)", (gb_cmp[c], y),
                    xytext=(10, 6), textcoords="offset points", fontsize=12.5, color=SERIES[2], va="bottom")
        ax.set_xscale("log")
        ax.set_xlim(250, 6e5)
        ax.set_title(COND_SLIDE[c])
        ax.set_xlabel("operações por candidato (MACs, escala log)")
        ax.grid(True, axis="both")
        ax.tick_params(axis="y", colors=MUTED)
        ax.yaxis.set_major_formatter(COMMA)
        lo = min(tab[(c, k)][0] for _, _, k, _ in pts)
        ax.set_ylim(lo - 1.2, max(lo + 3.2, y + 1))
    axes[0].set_ylabel("SP máximo no teste (%)")
    title = "A rede enxuta (32-16) custa 7× o Baseline; a 128-64-32, 46×; o SP é compatível"
    sub = "custo por candidato × desempenho; menos operações e mais SP é melhor"
    note = ("MACs: multiplicações e acumulações (revisao/analise/custo/custo.json). Gradient boosting: comparações por "
            "candidato (auditoria/analise/custo.md), não comparáveis a MACs. SP: média ± desvio dos 15 modelos "
            "(auditoria/analise/tabela_modelos_auditoria.csv).")
    frame(fig, title, note, top=0.83, bottom=0.15, subtitle=sub)
    fig.subplots_adjust(left=0.08, right=0.97, wspace=0.22)
    save(fig, "rev_custo")
    src("rev_custo", R / "revisao/analise/custo/custo.json", R / "auditoria/analise/custo.md", TAB)


REV7 = [("Baseline (ajustado)", "Baseline (ajustado)", SERIES[0]),
        ("Baseline (protocolo da tese)", "Baseline (tese)", SERIES[0]),
        ("DeepNN (ajustada)", "DeepNN (ajustada)", SERIES[1]),
        ("DeepNN + Regul. (ajustada)", "DeepNN + Regul. (ajustada)", SERIES[1]),
        ("AE + Classif. (ajustado)", "AE + Classif. (ajustado)", SERIES[1]),
        ("Regressão logística", "Regressão logística", REF),
        ("Gradient boosting (100 anéis)", "Gradient boosting", SERIES[2])]


def rev_sp_empilhamento():
    """SP máximo sem empilhamento e com empilhamento (15 modelos) para os 7 modelos da tabela do slide 25."""
    tab = sp_tab()
    fig, axes = plt.subplots(1, 2, figsize=(W, H), sharey=True, sharex=True)
    drops = {}
    for ax, (a, b, ttl) in zip(axes, (("mu0", "mu250_300", "anéis sem corte"), ("mu0_l0", "mu250_300_l0", "corte 2σ"))):
        for y, (key, lab, col) in enumerate(REV7):
            (x0, s0), (x1, s1) = tab[(a, key)], tab[(b, key)]
            drops[(ttl, lab)] = x0 - x1
            ax.plot([x1, x0], [y, y], color=GRID, lw=4, zorder=1)
            ax.errorbar([x0], [y], xerr=[s0], fmt="o", ms=11, color=col, mec=SURFACE, mew=1.5, zorder=3)
            ax.errorbar([x1], [y], xerr=[s1], fmt="o", ms=11, color=col, mfc=SURFACE, mew=2, zorder=3)
            ax.annotate(("−" + br(x0 - x1)), ((x0 + x1) / 2, y), xytext=(0, 9), textcoords="offset points",
                        ha="center", fontsize=13, color=MUTED)
        ax.set_title(ttl)
        ax.set_xlabel("SP máximo no teste (%)")
        ax.xaxis.set_major_formatter(COMMA)
        ax.set_xlim(82.5, 97.8)
    axes[0].set_yticks(range(len(REV7)), [lab for _, lab, _ in REV7], fontsize=14)
    axes[0].set_ylim(len(REV7) - 0.4, -0.7)
    h = [Line2D([], [], marker="o", ls="none", ms=11, color=MUTED, label="µ = 0"),
         Line2D([], [], marker="o", ls="none", ms=11, color=MUTED, mfc=SURFACE, mew=2,
                label="treino ⟨µ⟩ = 250, teste ⟨µ⟩ = 300")]
    fig.legend(handles=h, loc="upper left", ncol=2, bbox_to_anchor=(0.005, LEG_Y_SUB), fontsize=13)
    title = "Com empilhamento todos perdem 8 a 11 pontos; o gradient boosting perde menos"
    sub = "entre as quatro redes, a DeepNN + Regul. é a que perde menos; maior SP é melhor"
    note = ("Rótulo: queda de µ = 0 para 250 → 300, em pontos. Ponto: média dos 15 modelos; barra: ± desvio entre "
            "eles (só a variação do treino). Azul: Baseline; laranja: redes profundas; cinza: regressão logística; "
            "verde: gradient boosting.\nFonte: auditoria/analise/tabela_modelos_auditoria.csv.")
    frame(fig, title, note, top=0.78, bottom=0.17, subtitle=sub)
    fig.subplots_adjust(left=0.235, right=0.98, wspace=0.08)
    save(fig, "rev_sp_empilhamento")
    src("rev_sp_empilhamento", TAB)
    return drops


def rev_gi_t():
    """Fig. 3 do artigo para slide, com as quatro condições: t* no Tight, mesmo P_D, 15 modelos."""
    rows = [r for r in read_csv(GI_RES) if r["mode"] == "mesmo_pd" and r["op"] == "tight"]
    idx = {(r["cond"], r["model"], r["var"]): r for r in rows}
    fig, axes = plt.subplots(1, 4, figsize=(W, H), sharey=True, sharex=True)
    for ax, cond in zip(axes, COND_SLIDE):
        for i, (m, _, color, _) in enumerate(GI_MODELS):
            for v, _, off in GI_VARS:
                r = idx[(cond, m, v)]
                mean, sd = float(r["t_mean"]), float(r["t_sd"])
                ax.plot([max(mean - sd, 0), min(mean + sd, 1)], [i + off] * 2, color=color, lw=2, alpha=0.7)
                ax.plot([mean], [i + off], GI_MK[v], ms=10, color=color, mec=SURFACE, mew=1.2, zorder=3)
        ax.set_title(COND_SLIDE[cond], fontsize=14)
        ax.set_xlim(-0.03, 1.03)
        ax.xaxis.set_major_formatter(COMMA)
    axes[0].set_yticks(range(len(GI_MODELS)), [lab.replace(" (", "\n(") for _, lab, _, _ in GI_MODELS],
                       fontsize=13)
    axes[0].set_ylim(-0.6, len(GI_MODELS) - 0.4)
    fig.supxlabel(r"$t^\ast$: 0 = perfil do Tight do Baseline (tese), 1 = perfil do Loose", fontsize=14, color=MUTED,
                  y=0.15)
    h = [Line2D([], [], marker=GI_MK[v], ls="none", ms=10, color=MUTED, label=lab) for v, lab, _ in GI_VARS]
    fig.legend(handles=h, loc="upper left", ncol=3, bbox_to_anchor=(0.005, LEG_Y_SUB), fontsize=14)
    title = "No mesmo P_D, os não lineares aceitam perfil de ponto mais frouxo; o linear, não"
    sub = r"posição $t^\ast$ na régua Tight → Loose do Baseline (tese), ponto Tight; $t^\ast$ não é nota"
    note = ("Todos os modelos no mesmo P_D = 90 % (limiar recalibrado no teste: diagnóstico). Ponto: média de 15 "
            "folds; barra: ± 1 desvio. Régua refeita em cada fold com o Baseline da tese.\nFonte: "
            "revisao/gi_todos/resumo.csv.")
    frame(fig, title, note, top=0.78, bottom=0.24, subtitle=sub)
    fig.subplots_adjust(left=0.17, right=0.985, wspace=0.1)
    save(fig, "rev_gi_t")
    src("rev_gi_t", GI_RES)


def rev_gi_residuo():
    """Resíduo D_KL(q ‖ p_t*) no Tight por modelo, com a faixa do Medium do Baseline (tese) como escala."""
    rows = [r for r in read_csv(GI_RES) if r["mode"] == "mesmo_pd"]
    idx = {(r["cond"], r["model"], r["var"], r["op"]): r for r in rows}
    fig, axes = plt.subplots(1, 4, figsize=(W, H), sharey=True, sharex=True)
    xmax = 2.6
    for ax, cond in zip(axes, COND_SLIDE):
        med = [1e3 * float(idx[(cond, "baseline_tese", v, "medium")]["kl_mean"]) for v, _, _ in GI_VARS]
        ax.axvspan(min(med), max(med), color=GRID, alpha=0.9, zorder=0)
        for i, (m, _, color, _) in enumerate(GI_MODELS):
            for v, _, off in GI_VARS:
                r = idx[(cond, m, v, "tight")]
                mean, sd = 1e3 * float(r["kl_mean"]), 1e3 * float(r["kl_sd"])
                ax.plot([max(mean - sd, 0), min(mean + sd, xmax)], [i + off] * 2, color=color, lw=2, alpha=0.7)
                if mean > xmax:
                    ax.annotate(f"{br(mean)} ± {br(sd)} →", (xmax, i + off), xytext=(-2, 9),
                                textcoords="offset points", ha="right", va="center", fontsize=11, color=color)
                else:
                    ax.plot([mean], [i + off], GI_MK[v], ms=10, color=color, mec=SURFACE, mew=1.2, zorder=3)
        ax.set_title(COND_SLIDE[cond], fontsize=14)
        ax.set_xlim(0, xmax)
        ax.xaxis.set_major_formatter(COMMA)
    axes[0].set_yticks(range(len(GI_MODELS)), [lab.replace(" (", "\n(") for _, lab, _, _ in GI_MODELS],
                       fontsize=13)
    axes[0].set_ylim(-0.6, len(GI_MODELS) - 0.4)
    fig.supxlabel(r"resíduo fora da régua, $D_{\mathrm{KL}}(q\,\|\,p_{t^*})\times10^3$, no Tight", fontsize=14,
                  color=MUTED, y=0.15)
    h = [Line2D([], [], marker=GI_MK[v], ls="none", ms=10, color=MUTED, label=lab) for v, lab, _ in GI_VARS]
    h.append(Line2D([], [], color=GRID, lw=10, label="faixa do Medium do Baseline (tese)"))
    fig.legend(handles=h, loc="upper left", ncol=4, bbox_to_anchor=(0.005, LEG_Y_SUB), fontsize=14)
    title = "Fora da régua, lineares e não lineares ficam na mesma faixa"
    sub = r"o que separa os grupos é a posição $t^\ast$, não o afastamento da curva"
    note = ("Faixa cinza: resíduo do Medium do próprio Baseline (tese) projetado na mesma régua (escala; a D_KL por "
            "histograma é enviesada para cima). Ponto: média de 15 folds; barra: ± 1 desvio; sem teste de "
            "significância.\nFonte: revisao/gi_todos/resumo.csv.")
    frame(fig, title, note, top=0.78, bottom=0.24, subtitle=sub)
    fig.subplots_adjust(left=0.17, right=0.985, wspace=0.1)
    save(fig, "rev_gi_residuo")
    src("rev_gi_residuo", GI_RES)


def rev_fixa_5folds():
    """Figuras antigas da rodada inicial (configuração fixa, 5 folds) refeitas com mathtext e outro nome, para a
    reserva. Leem as cópias versionadas em relatorio/resultados/<cond>/ (as mesmas de results/<cond>/)."""
    import make_figures as mf
    mf.OUT = OUT
    orig_read = mf.read_csv
    mf.read_csv = lambda path: orig_read(str(path).replace("results/", "relatorio/resultados/", 1))
    orig_finish = mf.finish
    names = {"fig3_gi_t.png": "rev_fixa_gi_t", "fig5_gi_dkl.png": "rev_fixa_gi_dkl",
             "fig2_pf_mesmo_pd.png": "rev_fixa_pf_mesmo_pd"}

    def finish(fig, name):
        fig.savefig(OUT / f"{names[name]}.png", dpi=150)
        fig.savefig(OUT / f"{names[name]}.pdf")
        plt.close(fig)
        print(f"→ {OUT}/{names[name]}.png")
    mf.finish = finish
    try:
        mf.fig_t()
        mf.fig_dkl()
        mf.fig_pf()
    finally:
        mf.finish, mf.read_csv = orig_finish, orig_read
    for n, d in (("rev_fixa_gi_t", "gi_same_pd.csv"), ("rev_fixa_gi_dkl", "gi_same_pd.csv"),
                 ("rev_fixa_pf_mesmo_pd", "table_same_pd.csv")):
        src(n, *(R / c / d for c in (("mu0", "mu250_300") if "gi" in n else ("mu250_300", "mu250_300_l0"))))


def rev_pipeline():
    """Pipeline com o treino em 3 x 5 folds e 3 configurações e os classificadores de referência na avaliação.
    Usa a função de scripts/make_diagrams.py com outros textos; a figura original não é tocada."""
    import make_diagrams as md
    orig_save = md.save

    def save(fig, name):
        fig.savefig(OUT / f"{name}.png", dpi=200, facecolor="white", bbox_inches="tight", pad_inches=0.1)
        fig.savefig(OUT / f"{name}.pdf", facecolor="white", bbox_inches="tight", pad_inches=0.05)
        plt.close(fig)
        print(f"→ {OUT}/{name}.png")
    md.save = save
    try:
        md.fig_pipeline(treino="3 × 5 folds\n3 configurações\n(fixa, ajustada,\ntese)",
                        avaliacao="$P_D$, $P_F$, SP\ngeom. da informação\ntestes pareados\nclassificadores\nde referência",
                        name="rev_diagrama_pipeline")
        md.fig_architectures(baseline_name="Baseline", baseline_sub="NeuralRinger, 100-5-1\n511 parâmetros",
                             name="rev_diagrama_arquiteturas")
    finally:
        md.save = orig_save
    src("rev_diagrama_pipeline", "scripts/make_diagrams.py")
    src("rev_diagrama_arquiteturas", "scripts/make_diagrams.py")


def revisao_main():
    """Só as figuras novas da revisão técnica (prefixo rev_): não regera nenhuma figura original."""
    global SOURCES
    SOURCES = {}
    summary = []
    n = fig4_vantagem(digits=1, name="rev_vantagem_encolhe")
    summary.append(f"rev_vantagem_encolhe: GB acima da DeepNN + Regul. ajustada, significativo, em {n} de 4")
    best = rev_curvas_tese()
    summary.append("rev_curvas_tese: melhor época mediana do Baseline (tese): "
                   + "; ".join(f"{c} {v:.0f}" for c, v in best.items()))
    rev_ablacao()
    rev_custo()
    drops = rev_sp_empilhamento()
    summary.append("rev_sp_empilhamento: queda " + "; ".join(f"{k[0]}/{k[1]} {br(v, 2)}" for k, v in drops.items()))
    rev_gi_t()
    rev_gi_residuo()
    rev_fixa_5folds()
    rev_pipeline()
    lines = ["# Fontes das figuras novas da revisão técnica (prefixo rev_)", "",
             "Gerado por `python scripts/figuras_apresentacao.py --revisao`. Só resultados versionados.", ""]
    for name, srcs in SOURCES.items():
        lines += [f"## {name}", "", *[f"- {s}" for s in srcs], ""]
    lines += ["## Números conferidos ao gerar", "", *[f"- {s}" for s in summary], ""]
    (OUT / "fontes_revisao.md").write_text("\n".join(lines))
    print("\n".join(summary))


if __name__ == "__main__":
    if "--revisao" in sys.argv:
        revisao_main()
    else:
        main()
