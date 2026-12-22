#!/usr/bin/env python
"""Figuras do artigo IEEE (relatorio/artigo), a partir das funções de scripts/figuras_apresentacao.py.

Mesmos dados e mesmo desenho das figuras da apresentação, com três mudanças para o papel: fundo branco, sem título
nem rodapé (o texto deles vai para a legenda LaTeX) e tamanho menor, para a fonte ficar legível na largura de duas
colunas. Não treina nada.

  python scripts/figuras_artigo.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figuras_apresentacao as fa  # noqa: E402

OUT = Path("relatorio/artigo/figuras")
WHITE = "#ffffff"

fa.SURFACE = WHITE
plt.rcParams.update({"figure.facecolor": WHITE, "axes.facecolor": WHITE, "savefig.facecolor": WHITE})
fa.W, fa.H = 12.0, 6.0


def frame(fig, title, note, top=0.86, bottom=0.12, subtitle=None):
    """Sem título, subtítulo nem nota. As legendas e o rótulo comum do eixo x ficam em coordenadas fixas da figura;
    como a figura é menor que a do slide (a fonte não encolhe junto), as margens abrem um pouco para não sobrepor."""
    fig.subplots_adjust(top=top - 0.05, bottom=bottom + 0.07)


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", pad_inches=0.03)
    fig.savefig(OUT / f"{name}.png", dpi=150, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print(f"→ {OUT}/{name}.pdf")


fa.frame, fa.save = frame, save


def gi_absoluto():
    """t* absoluto no Tight, mesmo P_D, média ± desvio entre os 15 modelos (sem nível nulo)."""
    from matplotlib.lines import Line2D
    rows = [r for r in fa.read_csv(fa.GI_RES) if r["mode"] == "mesmo_pd" and r["op"] == "tight"]
    idx = {(r["cond"], r["model"], r["var"]): r for r in rows}
    fig, axes = plt.subplots(1, 2, figsize=(fa.W, fa.H), sharey=True)
    for ax, cond in zip(axes, ("mu0", "mu250_300")):
        for i, (m, _, color, _) in enumerate(fa.GI_MODELS):
            for v, _, off in fa.GI_VARS:
                r = idx[(cond, m, v)]
                y = i + off
                mean, sd = float(r["t_mean"]), float(r["t_sd"])
                lo, hi = max(mean - sd, 0.0), min(mean + sd, 1.0)
                ax.plot([lo, hi], [y, y], color=color, lw=2, solid_capstyle="round", alpha=0.7, zorder=2)
                ax.plot([mean], [y], fa.GI_MK[v], ms=10, color=color, mec=WHITE, mew=1.5, zorder=3)
        ax.set_title(fa.CONDS[cond])
        ax.set_xlim(-0.03, 1.03)
        ax.xaxis.set_major_formatter(fa.COMMA)
        ax.set_xlabel("t*   (0 = Tight da referência, 1 = Loose)")
    axes[0].set_yticks(range(len(fa.GI_MODELS)), [lab for _, lab, _, _ in fa.GI_MODELS])
    axes[0].set_ylim(-0.65, len(fa.GI_MODELS) - 0.45)
    h = [Line2D([], [], marker=fa.GI_MK[v], ls="none", ms=10, color=fa.MUTED, label=lab) for v, lab, _ in fa.GI_VARS]
    fig.legend(handles=h, loc="upper right", bbox_to_anchor=(0.99, 0.99), ncol=3, fontsize=13)
    fig.subplots_adjust(left=0.235, right=0.985, wspace=0.12, top=0.86, bottom=0.17)
    save(fig, "fig_gi_t_absoluto")


def main():
    fa.fig4_vantagem()
    fa.slide29_curvas_tese()
    gi_absoluto()


def ajustes_finais():
    """Fig. 1 com as linhas da referência mais fraca para a mais forte (ajustes finais, 15/12). Arquivo novo; a
    fig4_vantagem_encolhe original não é tocada."""
    fa.fig4_vantagem(name="fig1_vantagem_ordem", order=fa.ORDEM_FINAL)


if __name__ == "__main__":
    if "--ajustes-finais" in sys.argv:
        ajustes_finais()
    else:
        main()
