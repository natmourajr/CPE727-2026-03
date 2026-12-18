"""
Apoio aos scripts de treino: monta a configuração do treino (training/config.py +
nome, região e target da linha de comando), o modelo a partir dela e grava, ao lado
do checkpoint, a configuração usada (config.json) e as métricas (metrics.csv).
"""

import copy
import inspect
import json
import os

import numpy as np
from pytorch_lightning.loggers import CSVLogger

import torch
import pytorch_lightning as L

import config as cfg
from data_handler import corte_f_cancel, get_rings
from models import MODELOS, GeneratorCoordSoft, GeneratorCoordMask, GeneratorCoordSoftMult, init_weights
from training import config as tcfg
from utils import limites_regiao, coluna_lh


def aplicar_overrides(c: dict, overrides) -> None:
    """Aplica itens 'CHAVE=valor' (valor em JSON) a c; chaves aninhadas com ponto.

    Ex.: HIPERPARAMETROS.gamma_final=0.05, SCHEDULER_G_KWARGS.eta_min=5e-5.
    """
    for item in overrides or []:
        chave, _, valor = item.partition("=")
        *caminho, folha = chave.split(".")
        d = c
        for k in caminho:
            d = d[k]
        if folha not in d:
            raise ValueError(f"--set: chave inexistente: {chave!r}")
        d[folha] = json.loads(valor)


def montar_config(regiao: str, target: int, nome: str, model: str = None, overrides=None) -> dict:
    """Configuração de um treino, no formato de config.json.

    Todas as configurações (nomes em MAIÚSCULAS) de training/config.py, mais:
      TRAIN_NAME = nome; REGIAO = rótulo et<i>_eta<j>; MIN_ET, MAX_ET, MIN_ETA, MAX_ETA
      da região; TARGET; CONTAINER_LH_COL do target.
    model (opcional) substitui MODEL (usado pela busca). De HIPERPARAMETROS, só a
    entrada do modelo ativo é incluída.
    """
    c = {name: copy.deepcopy(getattr(tcfg, name)) for name in dir(tcfg) if name.isupper()}
    if model is not None:
        c["MODEL"] = model
    if c["MODEL"] not in MODELOS:
        raise ValueError(f"MODEL inválido: {c['MODEL']!r}. Opções: {list(MODELOS)}")
    if c["MODEL"] not in tcfg.HIPERPARAMETROS:
        raise ValueError(f"Faltam os hiperparâmetros de {c['MODEL']!r} em HIPERPARAMETROS (training/config.py).")
    c["HIPERPARAMETROS"] = copy.deepcopy(tcfg.HIPERPARAMETROS[c["MODEL"]])

    c["TRAIN_NAME"] = nome
    c["REGIAO"] = regiao
    c["MIN_ET"], c["MAX_ET"], c["MIN_ETA"], c["MAX_ETA"] = limites_regiao(regiao)
    c["TARGET"] = target
    c["CONTAINER_LH_COL"] = coluna_lh(target)
    aplicar_overrides(c, overrides)
    return c


def ler_rings(c: dict) -> np.ndarray:
    """Anéis brutos da região e do target da configuração (DATA_PATH de config.py).

    Com F_CANCEL_MIN na configuração, aplica o corte de qualidade (data_handler.corte_f_cancel)
    e grava em c["N_REMOVIDOS_F_CANCEL"] quantos eventos saíram, para ir ao config.json.
    """
    rings = get_rings(
        data_table_glob=cfg.DATA_PATH,
        target=c["TARGET"],
        et_bin_left=c["MIN_ET"],
        et_bin_right=c["MAX_ET"],
        eta_bin_left=c["MIN_ETA"],
        eta_bin_right=c["MAX_ETA"],
        et_col=c["ET_COL"],
        eta_col=c["ETA_COL"],
        container_lh_col=c["CONTAINER_LH_COL"],
        rings_col=c["RINGS_COL"],
    )
    if c.get("F_CANCEL_MIN") is not None:
        rings, c["N_REMOVIDOS_F_CANCEL"] = corte_f_cancel(rings, c["F_CANCEL_MIN"])
        print(f"  Corte f_cancel >= {c['F_CANCEL_MIN']}: {c['N_REMOVIDOS_F_CANCEL']} eventos removidos, "
              f"{rings.shape[0]} mantidos")
    return rings


def save_config(run_dir: str, c: dict) -> None:
    """Grava a configuração do treino em config.json na pasta do checkpoint."""
    # Classes (otimizadores, schedulers) são salvas pelo nome
    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump(c, f, indent=4, default=lambda obj: obj.__name__)


def build_model(c: dict, std_rings=None, mean_rings=None, dados_treino=None) -> L.LightningModule:
    """Instancia o modelo (redes, otimizadores e schedulers) a partir da configuração.

    `c` tem o formato de config.json (montar_config): c["HIPERPARAMETROS"] já é a entrada
    do modelo c["MODEL"]. std_rings (desvio por anel do treino) é obrigatório nos modelos
    *_Soft (projeção de energia), *_Mask (anéis constantes) e *_SoftMult (divisão pela soma).
    dados_treino (anéis do treino do fold em energia normalizada) vai às redes cujo __init__ o pede
    (crítico V8b: estatísticas das somas por camada; decoder V10: conjunto Z), com std/mean.
    """
    model_name = c["MODEL"]
    if model_name not in MODELOS:
        raise ValueError(f"MODEL inválido: {model_name!r}. Opções: {list(MODELOS)}")
    modelo_cls, gen_cls, crit_cls = MODELOS[model_name]
    gen_kwargs = {}
    if issubclass(gen_cls, (GeneratorCoordSoft, GeneratorCoordMask, GeneratorCoordSoftMult)):
        if std_rings is None:
            raise ValueError(f"{model_name} precisa de std_rings.")
        gen_kwargs["std_rings"] = std_rings
        gen_kwargs["mean_rings"] = mean_rings  # define o offset da projeção (sem padronização: mean = 0)
    crit_kwargs = {}
    for cls, kw in ((gen_cls, gen_kwargs), (crit_cls, crit_kwargs)):
        if "dados_treino" in inspect.signature(cls.__init__).parameters:
            if dados_treino is None or std_rings is None:
                raise ValueError(f"{model_name}: {cls.__name__} precisa de dados_treino e std_rings.")
            kw.update(std_rings=std_rings, mean_rings=mean_rings, dados_treino=dados_treino)
    gen = gen_cls(z_dim=c["Z_DIM"], num_channels=c["NUM_CHANNELS_G"], **gen_kwargs)
    crit = crit_cls(num_channels=c["NUM_CHANNELS_C"], **crit_kwargs)
    gen.apply(init_weights)
    crit.apply(init_weights)
    escala = c.get("ESCALA_INIT_SAIDA", 1.0)  # config.json antigos não têm a chave
    if escala != 1.0:
        with torch.no_grad():
            ultimas = getattr(gen.final_layer, "ultimas_convs", lambda: [gen.final_layer])()  # 7 cabeças: uma por cabeça
            for conv in ultimas:
                conv.weight.mul_(escala)

    if "encoder" in inspect.signature(modelo_cls.__init__).parameters:
        # VAE: gen é o decoder, crit é o encoder; um único otimizador (OPTIMIZER_G_*) para os dois
        return modelo_cls(
            decoder=gen,
            encoder=crit,
            optimizer=c["OPTIMIZER_G_CLASS"],
            optimizer_kwargs=c["OPTIMIZER_G_KWARGS"],
            scheduler=c["SCHEDULER_G_CLASS"],
            scheduler_kwargs=c["SCHEDULER_G_KWARGS"],
            z_dim=c["Z_DIM"],
            **c["HIPERPARAMETROS"],
        )

    return modelo_cls(
        generator=gen,
        critic=crit,
        optimizer_g=c["OPTIMIZER_G_CLASS"],
        optimizer_g_kwargs=c["OPTIMIZER_G_KWARGS"],
        optimizer_c=c["OPTIMIZER_C_CLASS"],
        optimizer_c_kwargs=c["OPTIMIZER_C_KWARGS"],
        scheduler_g=c["SCHEDULER_G_CLASS"],
        scheduler_g_kwargs=c["SCHEDULER_G_KWARGS"],
        scheduler_c=c["SCHEDULER_C_CLASS"],
        scheduler_c_kwargs=c["SCHEDULER_C_KWARGS"],
        z_dim=c["Z_DIM"],
        **c["HIPERPARAMETROS"],
    )


def adicionar_args_treino(parser) -> None:
    """--regiao, --target e --nome, obrigatórios em todo script de treino; --model opcional."""
    parser.add_argument("--regiao", required=True,
                        help="Rótulo et<i>_eta<j> da grade do neuralnet-lightning, ex.: et2_eta2 (30-40 GeV, crack).")
    parser.add_argument("--target", type=int, required=True, choices=[0, 1],
                        help="1: elétrons (lhtight); 0: jets (falham no lhvloose).")
    parser.add_argument("--nome", required=True,
                        help="Nome do treino (TRAIN_NAME): pasta em outputs/checkpoints/.")
    parser.add_argument("--model", default=None, choices=list(MODELOS),
                        help="Chave de models.MODELOS. Sem este argumento, vale MODEL de training/config.py. "
                             "Fixa o modelo na submissão: jobs na fila não dependem do config.py.")
    parser.add_argument("--set", dest="overrides", action="append", default=[], metavar="CHAVE=JSON",
                        help="Sobrescreve uma configuração, repetível; chaves aninhadas com ponto. "
                             "Ex.: --set HIPERPARAMETROS.gamma_final=0.05 --set SCHEDULER_G_KWARGS.eta_min=5e-5")


class MetricsLogger(CSVLogger):
    """Grava as métricas por época em metrics.csv dentro da pasta do checkpoint."""

    def __init__(self, run_dir: str):
        super().__init__(save_dir=run_dir, name="", version="")

    def log_hyperparams(self, *args, **kwargs) -> None:
        # Os hiperparâmetros já estão no config.json; evita um hparams.yaml duplicado.
        pass
