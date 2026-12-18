#!/usr/bin/env python
"""Diagramas do trabalho: arquiteturas testadas e pipeline (simulação + análise).

  python scripts/make_diagrams.py
Saídas: relatorio/figuras/diagrama_*.png (slides) e relatorio/artigo/figuras/diagrama_*.pdf (artigo e
dissertação; vetorial, fundo branco, fontes TrueType). Mesma paleta de scripts/make_figures.py.
Os números de neurônios e parâmetros vêm de src/tfdl/models.py.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from tfdl import plotfmt

plotfmt.install()                                    # símbolos em mathtext (P_D, R_had, D_KL…)
from matplotlib.patches import FancyBboxPatch

SERIES = ["#2a78d6", "#eb6834", "#1baf7a"]
TEXT, MUTED = "#0b0b0b", "#52514e"
INPUT, FROZEN, PANEL = "#8a8986", "#9db8d9", "#f4f3f0"
plt.rcParams.update({"font.size": 11, "text.color": TEXT, "pdf.fonttype": 42, "font.family": "DejaVu Sans"})
OUT_PNG, OUT_PDF = Path("relatorio/figuras"), Path("relatorio/artigo/figuras")


def save(fig, name):
    OUT_PNG.mkdir(parents=True, exist_ok=True)
    OUT_PDF.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG / f"{name}.png", dpi=200, facecolor="white", bbox_inches="tight", pad_inches=0.1)
    fig.savefig(OUT_PDF / f"{name}.pdf", facecolor="white", bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def arrow(ax, x0, y0, x1, y1, color=MUTED, ls="-", lw=1.4):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, linestyle=ls, shrinkA=0, shrinkB=0,
                                mutation_scale=12))


# ----------------------------------------------------------------------------------------------
# Arquiteturas
# ----------------------------------------------------------------------------------------------
def height(n):
    return 0.13 * n ** 0.5        # altura ∝ √neurônios, para 100 e 1 caberem na mesma escala


def layer(ax, x, yc, n, color, w=0.32, alpha=1.0, ls="-", hatch=False):
    h = height(n)
    ax.add_patch(FancyBboxPatch((x - w / 2, yc - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.06",
                                fc=color, ec=color, lw=1.6, alpha=alpha, linestyle=ls))
    if hatch:
        ax.add_patch(FancyBboxPatch((x - w / 2, yc - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.06",
                                    fc="none", ec=SERIES[0], lw=0, hatch="///"))
    ax.text(x, yc - h / 2 - 0.12, f"{n}", ha="center", va="top", fontsize=10, color=MUTED)


def chain(ax, xs, yc, sizes, colors, ls="-", **kw):
    for x, n, c in zip(xs, sizes, colors):
        layer(ax, x, yc, n, c, ls=ls, **kw)
    for xa, xb in zip(xs[:-1], xs[1:]):
        arrow(ax, xa + 0.18, yc, xb - 0.18, yc, ls=ls)


def fig_architectures(baseline_name="Baseline (Micael)", name="diagrama_arquiteturas",
                      baseline_sub="511 parâmetros"):
    """Sem argumentos, gera a figura original; scripts/figuras_apresentacao.py passa o nome da revisão."""
    fig, ax = plt.subplots(figsize=(13, 9.4))
    ax.set_xlim(0, 13)
    ax.set_ylim(-0.4, 11.2)
    ax.axis("off")
    left, x0, dx = 0.15, 3.4, 1.3
    X = [x0 + k * dx for k in range(7)]

    def title(y, name, sub):
        ax.text(left, y + 0.25, name, fontsize=13.5, fontweight="bold", va="center")
        ax.text(left, y - 0.05, sub, fontsize=10, color=MUTED, va="top", linespacing=1.3)

    hidden = [INPUT, SERIES[0], SERIES[0], SERIES[0], SERIES[1]]

    y = 10.3
    title(y, baseline_name, baseline_sub)
    chain(ax, X[:3], y, [100, 5, 1], [INPUT, SERIES[0], SERIES[1]])
    ax.text(X[2] + 0.5, y, "1 camada oculta de 5 neurônios, ReLU", va="center", color=MUTED, fontsize=10)

    y = 8.15
    title(y, "DeepNN", "23 297 parâmetros")
    chain(ax, X[:5], y, [100, 128, 64, 32, 1], hidden)
    ax.text(X[4] + 0.5, y, "3 camadas ocultas, ReLU", va="center", color=MUTED, fontsize=10)

    y = 5.75
    title(y, "DeepNN + Regul.", "23 745 parâmetros")
    chain(ax, X[:5], y, [100, 128, 64, 32, 1], hidden)
    for x, n in zip(X[1:4], (128, 64, 32)):
        ax.text(x, y - height(n) / 2 - 0.45, "BN · ReLU\nDropout 0,3", ha="center", va="top", fontsize=8.8,
                color=SERIES[2], linespacing=1.2)
    ax.text(X[4] + 0.5, y, "mesma arquitetura +\nnormalização em lote (BN), dropout\ne decaimento de pesos L2 = 10⁻⁴",
            va="center", color=MUTED, fontsize=10, linespacing=1.3)

    y = 2.75
    title(y, "AE + Classificador", "codificador: 8 808 parâm.\nclassificador: 161 parâm.\n(decodificador: 8 900)")
    chain(ax, X[:4], y, [100, 64, 32, 8], [INPUT, FROZEN, FROZEN, FROZEN])
    for x, n in zip(X[1:4], (64, 32, 8)):
        layer(ax, x, y, n, FROZEN, hatch=True)
    chain(ax, X[4:6], y, [16, 1], [SERIES[0], SERIES[1]])
    arrow(ax, X[3] + 0.18, y, X[4] - 0.18, y)
    yb = y + 0.95
    ax.plot([X[1] - 0.2, X[3] + 0.2], [yb, yb], color=SERIES[0], lw=1.2)
    ax.text((X[1] + X[3]) / 2, yb + 0.08, "codificador congelado (pesos do pré-treino)", ha="center", va="bottom",
            fontsize=9.5, color=SERIES[0])
    ax.plot([X[4] - 0.2, X[5] + 0.2], [yb, yb], color=MUTED, lw=1.2)
    ax.text((X[4] + X[5]) / 2, yb + 0.08, "classificador (único treinado)", ha="center", va="bottom",
            fontsize=9.5, color=MUTED)
    yd = y - 1.8
    chain(ax, X[4:7], yd, [32, 64, 100], [MUTED] * 3, alpha=0.35, ls="--")
    arrow(ax, X[3] + 0.1, y - 0.3, X[4] - 0.25, yd + 0.05, ls="--")
    ax.text(X[6] + 0.45, yd, "decodificador: usado só no\npré-treino (reconstrução por\nerro quadrático médio)",
            va="center", fontsize=9.5, color=MUTED, linespacing=1.3)

    ly = -0.15
    items = [(INPUT, False, "entrada: 100 anéis normalizados"), (SERIES[0], False, "camada oculta"),
             (SERIES[1], False, "saída: nota de 0 a 1"), (FROZEN, True, "camada congelada")]
    x = 3.0
    for c, hatch, txt in items:
        ax.add_patch(FancyBboxPatch((x, ly - 0.1), 0.25, 0.2, boxstyle="round,pad=0,rounding_size=0.04",
                                    fc=c, ec=SERIES[0] if hatch else c, hatch="///" if hatch else None, lw=1))
        ax.text(x + 0.35, ly, txt, va="center", fontsize=9.5, color=MUTED)
        x += 0.35 + 0.083 * len(txt) + 0.45
    ax.text(left, ly, "Altura ∝ √neurônios", va="center", fontsize=9.5, color=MUTED)
    save(fig, name)


# ----------------------------------------------------------------------------------------------
# Pipeline
# ----------------------------------------------------------------------------------------------
def box(ax, x, y, w, h, title, body, color):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.12", fc="white", ec=color,
                                lw=1.6))
    ax.add_patch(FancyBboxPatch((x, y + h - 0.08), w, 0.08, boxstyle="square,pad=0", fc=color, ec=color, lw=0))
    ax.text(x + 0.1, y + h - 0.22, title, fontsize=10.5, fontweight="bold", va="top")
    ax.text(x + 0.1, y + h - 0.62, body, fontsize=9, va="top", color=MUTED, linespacing=1.4)


TREINO_TXT = "k-fold, k = 5\n3 inicializações\nparada no SP máx.\nda validação"
AVALIACAO_TXT = "$P_D$, $P_F$, SP\ngeom. da informação\n($t^*$, $D_{KL}$, β)\ntestes pareados"


def fig_pipeline(treino=TREINO_TXT, avaliacao=AVALIACAO_TXT, name="diagrama_pipeline"):
    """Sem argumentos, gera a figura original. scripts/figuras_apresentacao.py passa os textos da revisão."""
    fig, ax = plt.subplots(figsize=(13, 6.0))
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 6.0)
    ax.axis("off")
    x0, gap, h = 0.75, 0.2, 1.85
    w = (12.9 - x0 - 5 * gap) / 6
    xs = [x0 + i * (w + gap) for i in range(6)]

    def lane(ybox, color, label, items):
        ax.add_patch(FancyBboxPatch((0.08, ybox - 0.18), 12.86, h + 0.36,
                                    boxstyle="round,pad=0,rounding_size=0.15", fc=PANEL, ec="none"))
        ax.text(0.38, ybox + h / 2, label, rotation=90, ha="center", va="center", fontsize=11.5,
                fontweight="bold", color=color, linespacing=1.2)
        for x, (t, b) in zip(xs, items):
            box(ax, x, ybox, w, h, t, b, color)
        for xa, xb in zip(xs[:-1], xs[1:]):
            arrow(ax, xa + w, ybox + h / 2, xb, ybox + h / 2)

    y1, y2 = 3.6, 0.95
    lane(y1, SERIES[0], "Simulação\n(Lorenzetti)", [
        ("Geração", "Pythia 8\nZ→ee (sinal)\njatos JF17 (fundo)\nminimum bias"),
        ("Transporte", "Geant4\nenergia depositada\nnas células"),
        ("Empilhamento", "sorteio de minimum\nbias por cruzamento\n" r"$\langle\mu\rangle$ = 0, 250, 300"),
        ("Digitalização", "forma do pulso\nruído eletrônico\nfiltragem ótima"),
        ("Reconstrução", "clusters, 100 anéis\n(sem corte e com\ncorte 2σ)\nshower shapes"),
        ("n-tupla", "um cluster por linha\n12 blocos de 500\neventos por amostra")])
    lane(y2, SERIES[1], "Análise\n(PyTorch)", [
        ("Seleção", "$E_T$ ≥ 15 GeV\n|η| < 2,47\nrótulo pela amostra"),
        ("Normalização", r"$r_k\,/\,\Sigma_j\,|r_j|$" "\nnos 100 anéis"),
        ("Divisão", "por evento\nteste: 1/5 (µ = 0)\nou conjunto à parte\n(µ = 300)"),
        ("Treino", treino),
        ("Limiares", "na validação\n$P_D$ = 90 / 95 / 99 %\nTight / Medium /\nLoose"),
        ("Avaliação", avaliacao)])

    xe, xs0 = xs[-1] + w / 2, xs[0] + w / 2
    ym = (y1 - 0.18 + y2 + h + 0.18) / 2
    ax.plot([xe, xe, xs0], [y1, ym, ym], color=MUTED, lw=1.4)
    arrow(ax, xs0, ym, xs0, y2 + h)
    ax.text((xe + xs0) / 2, ym + 0.06, "n-tuplas copiadas dos servidores, com conferência por sha256",
            ha="center", va="bottom", fontsize=9, color=MUTED, style="italic")
    ax.text(0.15, 0.3, "Cada rodada grava configuração, notas de teste e tabelas; rodadas catalogadas no MLflow;"
            " testes automatizados em integração contínua.", fontsize=9.5, color=MUTED, va="center")
    save(fig, name)


if __name__ == "__main__":
    fig_architectures()
    fig_pipeline()
