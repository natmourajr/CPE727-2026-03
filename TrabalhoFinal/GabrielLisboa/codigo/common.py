import logging
import os
from typing import Callable, Dict, Optional, Tuple

import numpy as np
import polars as pl
import torch.nn as nn
import yaml

from binary_training import RunPaths, TrainingConfig
from fastcalo_loader import ET, ETA, LABEL, N_RINGS, REGIONS, ROW_ID, DatasetConfig, FastCaloPreprocessor, load_region
from fastcalo_models import RINGS_ONLY, build_model

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CONFIG = os.path.join(HERE, "config.yaml")

MODELS = ["mlp_rings", "mlp", "kan", "cnn1d", "ftt"]


def setup_logging() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")


def load_config(path: str = DEFAULT_CONFIG) -> Dict:
    with open(path) as handle:
        cfg = yaml.safe_load(handle)
    for key in ("data_path", "results_dir"):
        cfg[key] = os.path.join(HERE, cfg[key])
    return cfg


def dataset_config(cfg: Dict, data_path: Optional[str] = None) -> DatasetConfig:
    return DatasetConfig(data_path=data_path or cfg["data_path"], **cfg["dataset"])


def training_config(cfg: Dict, model: str) -> TrainingConfig:
    return TrainingConfig(**{**cfg["training"], **cfg["models"][model]})


def run_paths(cfg: Dict, model: str, region: str) -> RunPaths:
    return RunPaths(os.path.join(cfg["results_dir"], model, region))


def network_builder(model: str) -> Callable[[], nn.Module]:
    n_shapes = 0 if model in RINGS_ONLY else 6
    return lambda: build_model(model, n_rings=N_RINGS, n_shapes=n_shapes)


def load_inputs(cfg: Dict, model: str, region: str, preprocessor: Optional[FastCaloPreprocessor] = None,
                data_path: Optional[str] = None) -> Tuple[np.ndarray, np.ndarray, Dict, FastCaloPreprocessor]:
    """(X, y, extra columns, preprocessor) of one region. The preprocessor is fitted if not given."""
    with_shapes = model not in RINGS_ONLY
    df = load_region(dataset_config(cfg, data_path), REGIONS[region], shower_shapes=with_shapes)
    if preprocessor is None:
        preprocessor = FastCaloPreprocessor(with_shapes).fit(df)
    X = preprocessor.transform(df)
    y = df[LABEL].cast(pl.Float32).to_numpy()
    extra = {name: df[name].to_numpy() for name in (ET, ETA, ROW_ID)}
    return X, y, extra, preprocessor
