"""
Estilo de todos os gráficos do módulo: ATLAS (mplhep) mais os ajustes de AJUSTES.
Tamanhos de fonte, grid e ticks vêm daqui; as funções de plot não fixam esses valores.
Para mudar a aparência de todos os gráficos, altere este arquivo.
Os tamanhos das figuras ficam em plot_config.py.
"""
import matplotlib.pyplot as plt
import mplhep as mh

AJUSTES = {
    "axes.titlesize": "x-large",
    "figure.titlesize": "xx-large",
    # Fundo discreto: sem ele, as legendas ficam ilegíveis sobre barras e histogramas
    "legend.frameon": True,
    "legend.framealpha": 0.8,
    "legend.edgecolor": "none",
    # Evita o "×10⁻²" na ponta do eixo, que sobrepõe o rótulo alinhado à direita
    "axes.formatter.limits": (-5, 6),
}


def aplicar_estilo():
    """Aplicado ao importar analise.visualisation (e, por consequência, analise.kfold)."""
    plt.style.use([mh.style.ATLAS, AJUSTES])
