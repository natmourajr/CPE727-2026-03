"""Dados por fold: conjunto real, partições treino/validação e sintéticos."""
import json
import os

import numpy as np
import pytorch_lightning as L

import config as cfg
from training import config as _tcfg_atual  # padrão para colunas ausentes em config.json antigos
from data_handler import get_rings, nomr_energy
from models import MODELOS
from utils import gerar_dados_sinteticos
from training.split import kfold_gan

LH_TREINOS_ANTIGOS = "OfflineElectronTriggerContainer.lhtight"  # config.json sem CONTAINER_LH_COL


def _pasta_checkpoint(pasta_kfold: str, fold: int) -> str:
    return os.path.join(pasta_kfold, f"fold_{fold:02d}", "checkpoints")

def carregar_config_kfold(pasta_kfold: str) -> dict:
    """Lê o config.json gravado no treino (fold 00)."""
    with open(os.path.join(_pasta_checkpoint(pasta_kfold, 0), "config.json")) as f:
        return json.load(f)

def _carregar_rings_en(tcfg: dict):
    """Conjunto real na escala de energia normalizada, com a seleção do config.json do treino.

    config.json sem TARGET é de um treino anterior ao filtro por target: os eventos são
    selecionados só pelo lhtight, para que os índices e o split sejam os mesmos do treino.
    Com F_CANCEL_MIN, aplica o mesmo corte de qualidade do treino.
    """
    return nomr_energy(get_rings(
        data_table_glob=cfg.DATA_PATH,
        target=tcfg.get("TARGET"),
        et_bin_left=tcfg["MIN_ET"],
        et_bin_right=tcfg["MAX_ET"],
        eta_bin_left=tcfg["MIN_ETA"],
        eta_bin_right=tcfg["MAX_ETA"],
        et_col=tcfg.get("ET_COL", _tcfg_atual.ET_COL),
        eta_col=tcfg.get("ETA_COL", _tcfg_atual.ETA_COL),
        container_lh_col=tcfg.get("CONTAINER_LH_COL", LH_TREINOS_ANTIGOS),
        rings_col=tcfg.get("RINGS_COL", _tcfg_atual.RINGS_COL),
        f_cancel_min=tcfg.get("F_CANCEL_MIN"),  # treinos anteriores ao corte: sem corte
    ))

def carregar_reais_kfold(pasta_kfold: str, folds: list = None):
    """
    Carrega o conjunto real uma vez, na escala de energia normalizada (mesma escala dos
    sintéticos desnormalizados), e os índices de treino e validação de cada fold em
    `folds` (None = todos). Retorna (rings, [(treino_idx, val_idx), ...]).

    Refaz a divisão com training.split.kfold_gan (KFold do sklearn), usando SEED e N_FOLDS
    do config.json do treino. Confere com o val_idx.npy gravado no treino; se ele não
    existir ou divergir, o treino usou a divisão antiga e deve ser lido com
    carregar_reais_kfold_.
    """
    tcfg = carregar_config_kfold(pasta_kfold)
    n_folds = tcfg["N_FOLDS"]
    if folds is None:
        folds = range(n_folds)

    rings_en = _carregar_rings_en(tcfg)
    n_samples = rings_en.shape[0]

    particoes = []
    for fold in folds:
        treino_idx, val_idx = kfold_gan(n_samples, n_folds, tcfg["SEED"], fold)
        caminho_idx = os.path.join(_pasta_checkpoint(pasta_kfold, fold), "val_idx.npy")
        if not os.path.exists(caminho_idx):
            raise ValueError(f"{caminho_idx} não existe: treino anterior à divisão por KFold do sklearn. "
                             "Use carregar_reais_kfold_.")
        if not np.array_equal(np.sort(np.load(caminho_idx)), np.sort(val_idx)):
            raise ValueError(f"{caminho_idx} diverge da divisão por KFold do sklearn: o treino usou a "
                             "divisão antiga (ou os dados/filtro mudaram). Use carregar_reais_kfold_ "
                             "para treinos antigos.")
        particoes.append((treino_idx, val_idx))
    return rings_en, particoes

def carregar_reais_kfold_(pasta_kfold: str, folds: list = None):
    """
    Versão LEGADA de carregar_reais_kfold, para treinos que dividiram os dados por
    permutação (antes do KFold do sklearn). Mesmo retorno: (rings, [(treino_idx, val_idx), ...]).

    Usa val_idx.npy quando o treino o gravou; caso contrário refaz o split antigo
    (permutação com SEED e N_FOLDS do config.json). O treino é o complemento da validação.
    """
    tcfg = carregar_config_kfold(pasta_kfold)
    n_folds = tcfg["N_FOLDS"]
    if folds is None:
        folds = range(n_folds)

    rings_en = _carregar_rings_en(tcfg)
    n_samples = rings_en.shape[0]

    # Mesmo shuffle do treino
    L.seed_everything(tcfg["SEED"])
    indices = np.random.permutation(n_samples)
    fold_size = n_samples // n_folds

    particoes = []
    for fold in folds:
        caminho_idx = os.path.join(_pasta_checkpoint(pasta_kfold, fold), "val_idx.npy")
        if os.path.exists(caminho_idx):
            val_idx = np.load(caminho_idx)
            if val_idx.max() >= n_samples:
                raise ValueError(f"{caminho_idx} tem índice {val_idx.max()}, mas a seleção atual tem {n_samples} "
                                 "eventos: os dados ou o filtro mudaram desde o treino.")
        else:
            val_start = fold * fold_size
            val_end = val_start + fold_size if fold < n_folds - 1 else n_samples
            val_idx = indices[val_start:val_end]
        treino_idx = np.setdiff1d(np.arange(n_samples), val_idx)
        particoes.append((treino_idx, val_idx))
    return rings_en, particoes

def gerar_sinteticos_folds(pasta_kfold: str, n_amostras: list, folds: list = None, device: str = "cpu",
                           padronizado: bool = False) -> list:
    """
    Gera, para cada fold em `folds` (None = 0..len(n_amostras)-1), n_amostras[i] eventos
    sintéticos com o last.ckpt do fold, desnormalizados com o mean/std do treino desse fold.
    A arquitetura vem do config.json. padronizado=True entrega a saída do modelo sem desnormalizar,
    no espaço padronizado (e - mean)/std do treino do fold. Entrega uma lista de arrays (n_folds, n_amostras, n_aneis).
    """
    tcfg = carregar_config_kfold(pasta_kfold)
    if folds is None:
        folds = range(len(n_amostras))
    sinteticos = []
    for fold, n in zip(folds, n_amostras):
        pasta = _pasta_checkpoint(pasta_kfold, fold)
        modelo_cls, gen_cls, crit_cls = MODELOS[tcfg.get("MODEL", "WGAN_GP")]  # config.json antigo = WGAN_GP
        sinteticos.append(gerar_dados_sinteticos(
            checkpoint_path=os.path.join(pasta, "last.ckpt"),
            lightning_module_cls=modelo_cls,
            generator=gen_cls(z_dim=tcfg["Z_DIM"], num_channels=tcfg["NUM_CHANNELS_G"]),
            critic_or_extractor=crit_cls(num_channels=tcfg["NUM_CHANNELS_C"]),
            num_amostras=n,
            mean_rings=np.load(os.path.join(pasta, "mean_rings.npy")),
            std_rings=np.load(os.path.join(pasta, "std_rings.npy")),
            z_dim=tcfg["Z_DIM"],
            device=device,
            padronizado=padronizado,
        ))
    return sinteticos

def reais_val_folds(pasta_kfold: str, rings: np.ndarray, particoes: list, folds: list = None,
                    padronizado: bool = False) -> list:
    """
    Validação real de cada fold: [rings[val_idx], ...]. padronizado=True aplica a cada fold o
    mean/std do treino dele, (e - mean)/std, o mesmo espaço de gerar_sinteticos_folds(padronizado=True).
    `folds` deve ser o mesmo passado a carregar_reais_kfold (None = todos).
    """
    if folds is None:
        folds = range(len(particoes))
    reais = []
    for fold, (_, val_idx) in zip(folds, particoes):
        val = rings[val_idx]
        if padronizado:
            pasta = _pasta_checkpoint(pasta_kfold, fold)
            val = padronizar_com(val, np.load(os.path.join(pasta, "mean_rings.npy")),
                                 np.load(os.path.join(pasta, "std_rings.npy")))
        reais.append(val)
    return reais

def padronizar_com(data: np.ndarray, mean_rings: np.ndarray, std_rings: np.ndarray) -> np.ndarray:
    """Padroniza com mean/std dados (inversa de Denorm_Rings)."""
    return (data - mean_rings) / std_rings

def metrica_por_fold(reais: list, fakes: list, funcao_metrica) -> np.ndarray:
    """Aplica funcao_metrica(real, fake) em cada fold. Retorna array (n_folds, n_aneis)."""
    return np.array([np.asarray(funcao_metrica(r, f)) for r, f in zip(reais, fakes)])

def _comparado_por_fold(rings: np.ndarray, particoes: list, sints: list, funcao_metrica):
    """
    Para cada fold, calcula funcao_metrica(real treino, real val) (referência de ruído) e
    funcao_metrica(real treino, sintético val). Fatia um fold por vez para não manter várias
    cópias do treino na memória. Retorna (ref, sint), cada um com shape (n_folds, n_aneis).
    """
    ref, sint = [], []
    for (treino_idx, val_idx), sint_val in zip(particoes, sints):
        real_treino = rings[treino_idx]
        ref.append(np.asarray(funcao_metrica(real_treino, rings[val_idx])))
        sint.append(np.asarray(funcao_metrica(real_treino, sint_val)))
        del real_treino
    return np.array(ref), np.array(sint)
