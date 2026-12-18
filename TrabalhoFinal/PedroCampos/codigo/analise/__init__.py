"""
Métricas e gráficos para comparar eventos reais e sintéticos. Ver README.md.

Os submódulos são importados sob demanda: o treino usa só `analise.stats` e
`analise.plot_config`, sem carregar os gráficos nem aplicar o estilo ATLAS.
"""
import importlib

_SUBMODULOS = {"plot_config", "stats", "estilo", "visualisation", "kfold"}


def __getattr__(nome):
    if nome in _SUBMODULOS:
        return importlib.import_module(f".{nome}", __name__)
    raise AttributeError(f"module {__name__!r} has no attribute {nome!r}")
