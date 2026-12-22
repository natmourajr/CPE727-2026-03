import re
import numpy as np
import inspect
import optuna
import polars as pl
import config as cfg
from training import config as tcfg
import torch
from typing import Union, Dict, Tuple, Any
from data_handler import Denorm_Rings
import pytorch_lightning as L
from data_handler import RingsDataModule, Denorm_Rings


def get_data(file_path):
    matrix = np.load(file_path)
    col_names = [f"ring_{i}" for i in range(matrix.shape[1])]
    return pl.from_numpy(matrix, schema=col_names)


# ---------------------------------------------------------------------------
# Regiões cinemáticas e seleção por target
# ---------------------------------------------------------------------------
# Grade E_T × |eta| do neuralnet-lightning (ai/binning/kinematics.py). E_T em MeV;
# o último bin de E_T é aberto. Rótulo: et<i>_eta<j>, ex.: et2_eta2 = 30-40 GeV, crack.
ET_EDGES = [15e3, 20e3, 30e3, 40e3, 50e3, float("inf")]
ETA_EDGES = [0.0, 0.8, 1.37, 1.54, 2.37, 2.5]  # eta0 barril, eta1 barril estendido, eta2 crack, eta3-4 tampa

# Coluna de likelihood por target: elétrons que passam no tight; jets que falham no vloose
COLUNAS_LH = {
    0: "OfflineElectronTriggerContainer.lhvloose",
    1: "OfflineElectronTriggerContainer.lhtight",
}


def limites_regiao(rotulo: str) -> tuple:
    """'et2_eta2' -> (min_et, max_et, min_eta, max_eta), intervalos fechados à esquerda."""
    m = re.fullmatch(r"et(\d+)_eta(\d+)", rotulo)
    if m is None:
        raise ValueError(f"Região inválida: {rotulo!r}. Formato: et<i>_eta<j>, ex.: et2_eta2.")
    et_bin, eta_bin = int(m.group(1)), int(m.group(2))
    if not 0 <= et_bin < len(ET_EDGES) - 1:
        raise ValueError(f"{rotulo!r}: bin de E_T deve estar entre 0 e {len(ET_EDGES) - 2}.")
    if not 0 <= eta_bin < len(ETA_EDGES) - 1:
        raise ValueError(f"{rotulo!r}: bin de eta deve estar entre 0 e {len(ETA_EDGES) - 2}.")
    return ET_EDGES[et_bin], ET_EDGES[et_bin + 1], ETA_EDGES[eta_bin], ETA_EDGES[eta_bin + 1]


def coluna_lh(target: int) -> str:
    """Coluna de likelihood usada na seleção de get_rings para o target."""
    if target not in COLUNAS_LH:
        raise ValueError(f"target deve ser 0 ou 1, recebido: {target!r}")
    return COLUNAS_LH[target]


def get_real_data(regiao: str, target: int, sigma_restriction: bool = True) -> np.ndarray:
    """
    Carrega, processa e desnormaliza os anéis reais da região (rótulo et<i>_eta<j>) e
    do target. Retorna (anéis, mean_rings, std_rings).
    """
    if sigma_restriction:
        data_path = "/home/pedro.campos/Desktop/DADOS/RINGER-RESTRICT/"
    else:
        data_path = "/home/pedro.campos/Desktop/DADOS/RINGER-NO-RESTRICT/"

    min_et, max_et, min_eta, max_eta = limites_regiao(regiao)

    datamodule = RingsDataModule(
        batch_size=tcfg.BATCH_SIZE,
        data_path=data_path,
        target=target,
        et_bin_left=min_et,
        et_bin_right=max_et,
        eta_bin_left=min_eta,
        eta_bin_right=max_eta,
        et_col=tcfg.ET_COL,
        eta_col=tcfg.ETA_COL,
        container_lh_col=coluna_lh(target),
        rings_col=tcfg.RINGS_COL,
    )

    datamodule.setup()

    real_normalized = datamodule.dataset.tensors[0].squeeze(1).numpy()

    real_matrix = Denorm_Rings(
        data=real_normalized,
        mean_rings=datamodule.mean_rings,
        std_rings=datamodule.std_rings
    )

    return real_matrix , datamodule.mean_rings, datamodule.std_rings

def get_trials_df(db_dir, study_name):
    db_path = f"sqlite:///{db_dir}/optuna_study.db"
    study = optuna.load_study(study_name=study_name, storage=db_path)
    
    df_trials = study.trials_dataframe()
    
    df_trials = df_trials[df_trials['state'] == 'COMPLETE'].copy()
    
    df_trials.drop(columns=['datetime_start', 'datetime_complete', 'duration', 'state'], 
                   errors='ignore', inplace=True)
                   
    df_trials.set_index('number', inplace=True)
    
    return df_trials

def carregar_modelo_lightning(
    checkpoint_path: str,
    lightning_module_cls: Any,
    generator: Any,
    critic_or_extractor: Any,
    device: str = "cpu",
):
    """
    Carrega o LightningModule a partir do checkpoint tratando corretamente
    os nomes dos parâmetros (critic vs feature_extractor) e tensores de cauda.
    """
    gen = generator() if isinstance(generator, type) else generator
    crit = critic_or_extractor() if isinstance(critic_or_extractor, type) else critic_or_extractor

    cls = lightning_module_cls if isinstance(lightning_module_cls, type) else type(lightning_module_cls)
    init_params = inspect.signature(cls.__init__).parameters

    kwargs = {"map_location": device}

    if "encoder" in init_params:
        # VAE (models/BVAE.py): o "gerador" é o decoder e a segunda rede é o encoder
        kwargs["decoder"] = gen
        kwargs["encoder"] = crit
    elif "feature_extractor" in init_params:
        kwargs["generator"] = gen
        kwargs["feature_extractor"] = crit
    else:
        kwargs["generator"] = gen
        kwargs["critic"] = crit

    if "q_low" in init_params and "q_high" in init_params:
        kwargs["q_low"] = torch.zeros(100)
        kwargs["q_high"] = torch.zeros(100)

    try:
        modelo = cls.load_from_checkpoint(checkpoint_path, **kwargs)
    except RuntimeError as e:
        if "size mismatch" in str(e):
            raise RuntimeError(
                f"\n❌ ERRO DE DIMENSÃO DOS PESOS ao carregar '{checkpoint_path}':\n"
                f"Os parâmetros do Generator ou Critic passados "
                f"(ex: num_channels) não conferem com os salvos no checkpoint.\n"
                f"Detalhe original: {e}"
            ) from e
        raise e

    modelo.to(device)
    modelo.eval()
    return modelo

def gerar_tensores_falsos(
    modelo: Any,
    num_amostras: int,
    z_dim: int = 100,
    device: str = "cpu"
) -> np.ndarray:
    """
    Gera tensores sintéticos normalizados a partir do modelo carregado.
    """
    modelo.eval()
    with torch.no_grad(): 
        z = torch.randn(num_amostras, z_dim, device=device)
        fake_tensor = modelo.generator(z)
        fake_norm = fake_tensor.squeeze(1).cpu().numpy() if fake_tensor.ndim == 3 else fake_tensor.cpu().numpy()
    return fake_norm

def gerar_dados_sinteticos(
    checkpoint_path: str,
    lightning_module_cls: Any,
    generator: Any,
    critic_or_extractor: Any,
    num_amostras: int,
    mean_rings: np.ndarray,
    std_rings: np.ndarray,
    z_dim: int = 100,
    device: str = "cpu",
    padronizado: bool = False,
) -> np.ndarray:
    """
    Carrega o modelo do checkpoint, gera tensores sintéticos e aplica a desnormalização
    para obter a matriz fake com valores físicos de energia.

    padronizado=True devolve a saída do modelo como ela é, no espaço padronizado
    (e - mean_rings) / std_rings, sem desnormalizar.
    """
    L.seed_everything(42)
    modelo = carregar_modelo_lightning(
        checkpoint_path=checkpoint_path,
        lightning_module_cls=lightning_module_cls,
        generator=generator,
        critic_or_extractor=critic_or_extractor,
        device=device
    )
    
    fake_norm = gerar_tensores_falsos(
        modelo=modelo,
        num_amostras=num_amostras,
        z_dim=z_dim,
        device=device
    )
    if padronizado:
        return fake_norm

    matriz_fake = Denorm_Rings(
        data=fake_norm,
        mean_rings=mean_rings,
        std_rings=std_rings,
    )
    return matriz_fake
