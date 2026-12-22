"""
Tabelão do experimento TSTR, a partir das tabelas longas de todas as regiões avaliadas.

Uso:
    # A partir da raiz do repositório, depois de TSTR.avaliacao em cada região
    python -m TSTR.report --modelo CNN

Reimplementa ai/evaluation/pd_table.py do neuralnet-lightning, com as fontes de treino
(real e cada modelo generativo) no lugar dos modelos e uma tabela para cada conjunto:
  - Média ± desvio de P_D, SP e F_A (em %) sobre todas as linhas de cada
    (fonte, conjunto, região, ponto de operação): N_FOLDS das GANs × N_FOLDS_INTERNOS.
  - Tabela integrada: para cada (fonte, conjunto, fold_teste, fold_validacao, ponto de
    operação), as contagens de todas as regiões são somadas (P_D = soma TP / soma sinal)
    antes da média ± desvio.

Saída: outputs/TSTR/<NOME_EXPERIMENTO>/<MODELO>/tabelao/
  - agregado.csv e integrado_long.csv
  - pareado.csv (cada fonte sintética − real, por fold externo, com Wilcoxon)
  - <conjunto>_<ponto>.tex/.html (uma linha por |eta| × fonte, colunas por E_T)
  - <conjunto>_integrado.tex/.html (uma linha por fonte, colunas por ponto de operação)
"""

import argparse
import glob
import math
import os
import re

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from TSTR import config as tstr_cfg
from TSTR.avaliacao import COLUNAS_LONGAS, CONJUNTOS
from TSTR.metrics import sp_index
from TSTR.treino import FONTES, adicionar_arg_modelo, pasta_do_experimento

# Grade E_T × |eta| do neuralnet-lightning (ai/binning/kinematics.py), só para os rótulos
ET_EDGES = [15e3, 20e3, 30e3, 40e3, 50e3, float("inf")]  # MeV
ETA_EDGES = [0.0, 0.8, 1.37, 1.54, 2.37, 2.5]

#: Métricas de cada grupo de colunas: (coluna, cabeçalho em texto, cabeçalho em LaTeX)
TABLE_METRICS = [
    ("pd", "PD[%]", r"$P_D$[\%]"),
    ("sp", "SP[%]", r"$SP$[\%]"),
    ("fa", "FA[%]", r"$F_A$[\%]"),
]

ROTULO_CONJUNTO = {"validacao": "validação", "teste": "teste", "teste_sem_copia": "teste sem cópias"}
ROTULO_FONTE = {"real": "real", "WGAN_GP": "WGAN-GP", "R3GAN": "R3GAN", "BVAE": "β-VAE", "BVAE_media": "β-VAE (média)"}


# ------------------------------------------------------------------ rótulos

def et_range_str(et_bin: int, latex: bool) -> str:
    lo, hi = ET_EDGES[et_bin] / 1e3, ET_EDGES[et_bin + 1] / 1e3
    if latex:
        et = r"E_T[\mathrm{GeV}]"
        return f"${et} > {lo:g}$" if math.isinf(hi) else f"${lo:g} < {et} < {hi:g}$"
    return f"> {lo:g} GeV" if math.isinf(hi) else f"{lo:g}-{hi:g} GeV"


def eta_range_str(eta_bin: int, latex: bool) -> str:
    lo, hi = ETA_EDGES[eta_bin], ETA_EDGES[eta_bin + 1]
    return rf"${lo:.2f} < |\eta| < {hi:.2f}$" if latex else f"{lo:.2f}-{hi:.2f}"


# ------------------------------------------------------------------ números

def coletar(pasta_experimento: str) -> pd.DataFrame:
    """Junta os <regiao>/metricas/folds_long.csv de todas as regiões avaliadas."""
    caminhos = sorted(glob.glob(os.path.join(pasta_experimento, "*", "metricas", "folds_long.csv")))
    if not caminhos:
        raise FileNotFoundError(f"Nenhum folds_long.csv em {pasta_experimento}. Rode TSTR.avaliacao antes.")
    for caminho in caminhos:
        print(f"  {caminho}")
    return pd.concat([pd.read_csv(c)[COLUNAS_LONGAS] for c in caminhos], ignore_index=True)


def integrar(longa: pd.DataFrame) -> pd.DataFrame:
    """
    Soma as regiões em cada (fonte, conjunto, fold_teste, fold_validacao, ponto de operação),
    como o _pool do neuralnet-lightning: as taxas vêm das contagens somadas, não da média
    das taxas, para uma região pequena não pesar tanto quanto uma grande.
    """
    chaves = ["model", "fonte", "conjunto", "fold_teste", "fold_validacao", "operating_point"]
    trabalho = longa.assign(_tp=longa["pd"] * longa["n_signal"], _fp=longa["fa"] * longa["n_background"])
    soma = trabalho.groupby(chaves).agg(
        n_signal=("n_signal", "sum"),
        n_background=("n_background", "sum"),
        target_pd=("target_pd", "first"),
        _tp=("_tp", "sum"),
        _fp=("_fp", "sum"),
    ).reset_index()

    soma["pd"] = np.where(soma["n_signal"] > 0, soma["_tp"] / soma["n_signal"], 0.0)
    soma["fa"] = np.where(soma["n_background"] > 0, soma["_fp"] / soma["n_background"], 0.0)
    soma["sp"] = sp_index(soma["pd"], soma["fa"])
    # Sem sentido depois de somar: cada região tem o seu corte, e AUCs não se somam
    soma["threshold"] = np.nan
    soma["auc_roc"] = np.nan
    soma["auc_pr"] = np.nan
    soma["et_bin"] = -1
    soma["eta_bin"] = -1
    return soma[COLUNAS_LONGAS]


def agregar(longa: pd.DataFrame) -> pd.DataFrame:
    """Média ± desvio (em %) sobre todas as linhas de cada (fonte, conjunto, região, ponto)."""
    chaves = ["model", "fonte", "conjunto", "et_bin", "eta_bin", "operating_point"]
    trabalho = longa.copy()
    for coluna in ("pd", "sp", "fa"):
        trabalho[coluna] = trabalho[coluna] * 100.0

    agregado = trabalho.groupby(chaves).agg(
        pd_mean=("pd", "mean"), pd_std=("pd", "std"),
        sp_mean=("sp", "mean"), sp_std=("sp", "std"),
        fa_mean=("fa", "mean"), fa_std=("fa", "std"),
        n_linhas=("pd", "size"),
    ).reset_index()

    # Uma única linha dá std = NaN; 0.0 é a leitura honesta (nenhuma dispersão observada)
    for coluna in [c for c in agregado.columns if c.endswith("_std")]:
        agregado[coluna] = agregado[coluna].fillna(0.0)
    return agregado


def parear(longa: pd.DataFrame) -> pd.DataFrame:
    """
    Diferença de SP, F_A e AUC (fonte sintética − real), pareada por fold externo. Cada fold entra com
    a média dos folds internos, que compartilham a GAN e o teste e não são independentes.
    """
    chaves = ["conjunto", "et_bin", "eta_bin", "operating_point"]
    por_fold = longa.groupby(chaves + ["fonte", "fold_teste"])[["sp", "fa", "auc_roc"]].mean()
    linhas = []
    for (*grupo, fonte), bloco in por_fold.groupby(level=chaves + ["fonte"]):
        if fonte == "real":
            continue
        real = por_fold.xs((*grupo, "real"), level=chaves + ["fonte"])
        dif = (bloco.droplevel(chaves + ["fonte"]) - real).dropna()
        for metrica in dif:
            d = dif[metrica]
            linhas.append({**dict(zip(chaves, grupo)), "fonte": fonte, "metrica": metrica, "n_folds": len(d),
                           "real": real[metrica].mean(), "dif_media": d.mean(), "dif_dp": d.std(),
                           "wilcoxon_p": wilcoxon(d).pvalue if len(d) > 1 and d.any() else np.nan})
    return pd.DataFrame(linhas)


# ------------------------------------------------------------------ tabelas

def format_cell(mean: float, std: float, decimals: int = 2, latex: bool = False) -> str:
    if pd.isna(mean):
        return "--"
    separator = r" $\pm$ " if latex else "±"
    return f"{mean:.{decimals}f}{separator}{std:.{decimals}f}"


def _pivot(agregado: pd.DataFrame, linhas: list, grupo: str, index: pd.Index, grupos: list, latex: bool) -> pd.DataFrame:
    """Uma linha por `index`, um par (grupo, métrica) por coluna, células em média ± desvio."""
    nomes = [tex if latex else texto for _, texto, tex in TABLE_METRICS]
    celulas = pd.DataFrame(
        {
            nome: [format_cell(m, s, latex=latex) for m, s in zip(agregado[f"{chave}_mean"], agregado[f"{chave}_std"])]
            for nome, (chave, _, _) in zip(nomes, TABLE_METRICS)
        },
        index=pd.MultiIndex.from_frame(agregado[linhas + [grupo]]),
    )
    larga = celulas.unstack(grupo).swaplevel(axis=1)
    return larga.reindex(index=index, columns=pd.MultiIndex.from_product([grupos, nomes])).fillna("--")


def _fontes(agregado: pd.DataFrame) -> list:
    return [ROTULO_FONTE[f] for f in FONTES if f in set(agregado["fonte"])]


def tabela_regioes(agregado: pd.DataFrame, conjunto: str, ponto: str, latex: bool) -> pd.DataFrame:
    """Uma linha por (|eta|, fonte), um grupo de colunas por região de E_T."""
    parte = agregado[(agregado["conjunto"] == conjunto) & (agregado["operating_point"] == ponto)]
    parte = parte.sort_values(["eta_bin", "et_bin"]).assign(
        eta=lambda d: [eta_range_str(int(v), latex) for v in d["eta_bin"]],
        et=lambda d: [et_range_str(int(v), latex) for v in d["et_bin"]],
        fonte=lambda d: d["fonte"].map(ROTULO_FONTE),
    )
    index = pd.MultiIndex.from_product([parte["eta"].unique(), _fontes(agregado)], names=["Det. Region", "Fonte"])
    grupos_et = list(parte.sort_values("et_bin")["et"].unique())
    return _pivot(parte, ["eta", "fonte"], "et", index, grupos_et, latex)


def tabela_integrada(agregado: pd.DataFrame, conjunto: str, latex: bool) -> pd.DataFrame:
    """Uma linha por fonte, um grupo de colunas por ponto de operação."""
    parte = agregado[agregado["conjunto"] == conjunto].assign(fonte=lambda d: d["fonte"].map(ROTULO_FONTE))
    pontos = [p for p in tstr_cfg.PONTOS_OPERACAO if p in set(parte["operating_point"])]
    return _pivot(parte, ["fonte"], "operating_point", pd.Index(_fontes(agregado), name="Fonte"), pontos, latex)


def _to_latex(larga: pd.DataFrame, caption: str, label: str) -> str:
    """Fragmento LaTeX pronto para \\input{}, com a coluna de P_D de cada grupo sombreada."""
    colunas_pd = [c for c in larga.columns if c[1] == TABLE_METRICS[0][2]]
    tabular = larga.style.map(
        lambda v: "" if v == "--" else "cellcolor:{green!25};", subset=colunas_pd
    ).to_latex(
        hrules=True,
        multicol_align="c",
        multirow_align="naive",
        clines="skip-last;data" if larga.index.nlevels > 1 else None,
        column_format="l" * larga.index.nlevels + "c" * len(larga.columns),
    )
    tabular = re.sub(r"\\cline\{[^}]*\}\n(\\bottomrule)?", lambda m: m.group(1) or "\\midrule\n", tabular)
    return "\n".join([
        "% Gerado por TSTR/report.py - não editar à mão.",
        "% Requer: \\usepackage{booktabs}, \\usepackage[table]{xcolor}, \\usepackage{graphicx}",
        "\\begin{table}[htbp]",
        "\\centering",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        "\\resizebox{\\textwidth}{!}{%",
        tabular.rstrip(),
        "}",
        "\\end{table}",
        "",
    ])


def _to_html(larga: pd.DataFrame, titulo: str) -> str:
    colunas_pd = [c for c in larga.columns if c[1] == TABLE_METRICS[0][1]]
    return larga.style.map(
        lambda v: "" if v == "--" else "background-color: #d6f5d6;", subset=colunas_pd
    ).set_caption(titulo).set_table_styles(
        [{"selector": "th, td", "props": "border: 1px solid #bbb; padding: 2px 8px; text-align: center;"}]
    ).to_html()


def escrever_tabela(pasta: str, nome: str, tex: pd.DataFrame, texto: pd.DataFrame, titulo: str) -> None:
    for extensao, conteudo in (("tex", _to_latex(tex, titulo, f"tab:tstr_{tstr_cfg.MODELO.lower()}_{nome}")), ("html", _to_html(texto, titulo))):
        caminho = os.path.join(pasta, f"{nome}.{extensao}")
        with open(caminho, "w") as f:
            f.write(conteudo)
        print(f"  {caminho}")


# ------------------------------------------------------------------ main

def main() -> None:
    pasta_experimento = pasta_do_experimento()
    pasta_saida = os.path.join(pasta_experimento, "tabelao")
    os.makedirs(pasta_saida, exist_ok=True)

    print("Tabelas longas encontradas:")
    longa = coletar(pasta_experimento)
    integrada = integrar(longa)
    agregado = agregar(longa)
    agregado_integrado = agregar(integrada)

    agregado.to_csv(os.path.join(pasta_saida, "agregado.csv"), index=False)
    integrada.to_csv(os.path.join(pasta_saida, "integrado_long.csv"), index=False)
    parear(longa).to_csv(os.path.join(pasta_saida, "pareado.csv"), index=False)

    print("Tabelas:")
    for conjunto in CONJUNTOS:
        if conjunto not in set(agregado["conjunto"]):
            continue
        for ponto in tstr_cfg.PONTOS_OPERACAO:
            titulo = f"TSTR ({tstr_cfg.MODELO}), {ROTULO_CONJUNTO[conjunto]}, ponto {ponto}"
            escrever_tabela(
                pasta_saida, f"{conjunto}_{ponto}",
                tabela_regioes(agregado, conjunto, ponto, latex=True),
                tabela_regioes(agregado, conjunto, ponto, latex=False),
                titulo,
            )
        titulo = f"TSTR ({tstr_cfg.MODELO}), {ROTULO_CONJUNTO[conjunto]}, integrado"
        escrever_tabela(
            pasta_saida, f"{conjunto}_integrado",
            tabela_integrada(agregado_integrado, conjunto, latex=True),
            tabela_integrada(agregado_integrado, conjunto, latex=False),
            titulo,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    adicionar_arg_modelo(parser)
    tstr_cfg.MODELO = parser.parse_args().modelo
    main()
