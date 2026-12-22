import glob
import os
from collections import defaultdict
from dataclasses import dataclass
from typing import List, Sequence

import polars as pl

N_RINGS = 100

# Rings per calorimeter layer: PS, EM1, EM2, EM3, HAD1, HAD2, HAD3.
LAYER_RINGS = (8, 64, 8, 8, 4, 4, 4)

# FastCalo cluster variables used to build the shower shapes.
SHOWER_SHAPE_SOURCES = [
    "trig_L2_calo_e237",
    "trig_L2_calo_e277",
    "trig_L2_calo_emaxs1",
    "trig_L2_calo_e2tsts1",
    "trig_L2_calo_ehad1",
    "trig_L2_calo_fracs1",
    "trig_L2_calo_weta2",
    "trig_L2_calo_wstot",
]

LABEL, ET, ETA, ROW_ID, RINGS = "label", "et", "eta", "row_id", "rings"


@dataclass(frozen=True)
class Region:
    """Et x |eta| cell. Et in MeV."""

    name: str
    et_min: float
    et_max: float
    eta_min: float
    eta_max: float

    def filter(self) -> pl.Expr:
        et = pl.col(ET).cast(pl.Float64)
        abs_eta = pl.col(ETA).cast(pl.Float64).abs()
        return ((et >= self.et_min) & (et < self.et_max)
                & (abs_eta >= self.eta_min) & (abs_eta < self.eta_max))


REGIONS = {
    "barrel": Region("barrel", 30e3, 40e3, 0.0, 0.8),
    "crack": Region("crack", 30e3, 40e3, 1.37, 1.54),
}


@dataclass(frozen=True)
class DatasetConfig:
    """
    Column names of the parquet files and the training selection.

    A signal row (label 1) is kept when every column in `signal_cuts` is true. A background row
    is kept when `background_col` is in `background_values` and every column in
    `background_vetoes` is false.
    """

    data_path: str
    rings_col: str
    et_col: str
    eta_col: str
    label_col: str
    id_col: str
    background_col: str
    background_values: Sequence[str]
    signal_cuts: Sequence[str]
    background_vetoes: Sequence[str]


def list_files(data_path: str) -> List[str]:
    """Parquet files under `data_path`, sorted by folder and name."""
    pattern = os.path.join(data_path, "**", "*.parquet") if os.path.isdir(data_path) else data_path
    per_folder = defaultdict(list)
    for path in glob.glob(pattern, recursive=True):
        if os.path.isfile(path):
            per_folder[os.path.dirname(path)].append(path)
    return [path for folder in sorted(per_folder) for path in sorted(per_folder[folder])]


def selection(config: DatasetConfig) -> pl.Expr:
    is_signal = pl.col(config.label_col).cast(pl.Int8) == 1
    signal = is_signal
    for column in config.signal_cuts:
        signal = signal & pl.col(column).cast(pl.Boolean).fill_null(False)
    background = ~is_signal & pl.col(config.background_col).is_in(list(config.background_values))
    for column in config.background_vetoes:
        background = background & ~pl.col(column).cast(pl.Boolean).fill_null(True)
    return signal | background


def load_region(config: DatasetConfig, region: Region, shower_shapes: bool = True) -> pl.DataFrame:
    """
    Selected rows of one region, with columns label, et, eta, row_id, rings (list of 100 values)
    and, if `shower_shapes`, the FastCalo variables the shower shapes are built from. The row
    order is deterministic, so fold indices remain valid across calls.
    """
    files = list_files(config.data_path)
    if not files:
        raise FileNotFoundError(f"No parquet file found under '{config.data_path}'.")

    columns = [
        pl.col(config.label_col).cast(pl.Int8).alias(LABEL),
        pl.col(config.et_col).alias(ET),
        pl.col(config.eta_col).alias(ETA),
        pl.col(config.id_col).alias(ROW_ID),
        pl.col(config.rings_col).alias(RINGS),
    ]
    if shower_shapes:
        columns += [pl.col(name) for name in SHOWER_SHAPE_SOURCES]

    frame = (pl.scan_parquet(files, low_memory=True)
             .filter(selection(config))
             .select(columns)
             .filter(region.filter()))
    df = frame.collect(engine="streaming")
    if df.is_empty():
        raise ValueError(f"No rows selected in region '{region.name}'.")
    return df
