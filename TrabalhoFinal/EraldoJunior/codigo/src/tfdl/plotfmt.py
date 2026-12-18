"""Símbolos em mathtext nas figuras (revisão técnica de 15/12, item B.22).

Os scripts de figura escrevem rótulos como "P_D", "R_had" e "D_KL" em texto puro, e o matplotlib os desenha com o
sublinhado literal. ``install()`` faz todo texto desenhado (títulos, eixos, ticks, legendas, anotações, notas) passar
por ``mt``, que troca esses símbolos pela forma em mathtext. Textos que já têm "$" ficam como estão.
"""
from __future__ import annotations

import re

MT = {
    "D_KL": r"$D_{\mathrm{KL}}$",
    "E_ratio": r"$E_{\mathrm{ratio}}$",
    "R_had": r"$R_{\mathrm{had}}$",
    "R_η": r"$R_\eta$",
    "R_eta": r"$R_\eta$",
    "P_D": r"$P_{\mathrm{D}}$",
    "P_F": r"$P_{\mathrm{F}}$",
    "E_T": r"$E_{\mathrm{T}}$",
}
_RE = re.compile("|".join(re.escape(k) for k in sorted(MT, key=len, reverse=True)) + r"(?![A-Za-z_])")


def mt(s):
    """Troca os símbolos com sublinhado literal pela forma em mathtext; não mexe em textos que já têm "$"."""
    if not isinstance(s, str) or "$" in s or "_" not in s:
        return s
    return _RE.sub(lambda m: MT[m.group(0)], s)


def install():
    """Aplica ``mt`` a todo texto do matplotlib (idempotente)."""
    from matplotlib.text import Text
    if getattr(Text.set_text, "_mathtext", False):
        return
    orig = Text.set_text

    def set_text(self, s):
        return orig(self, mt(s) if isinstance(s, str) else s)

    set_text._mathtext = True
    Text.set_text = set_text
