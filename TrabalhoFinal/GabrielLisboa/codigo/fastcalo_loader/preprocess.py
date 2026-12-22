import json
from typing import List

import numpy as np
import polars as pl

from fastcalo_loader.loader import ET, N_RINGS, RINGS

SHOWER_SHAPES = ["reta", "eratio", "rhad1", "fracs1", "weta2", "wstot"]

# Values the FastCalo variables take when they were not computed.
SENTINELS = [-999.0, -9999.0]

CLIP_SIGMA = 10.0


def norm1_rings(df: pl.DataFrame) -> np.ndarray:
    """(N, 100) rings divided by the absolute sum of each event; NaN and -999 set to zero."""
    rings = np.asfortranarray(df[RINGS].list.to_array(N_RINGS).to_numpy().astype(np.float32))
    np.nan_to_num(rings, copy=False, nan=0.0)
    rings[rings == -999] = 0.0
    total = np.abs(rings.sum(axis=1, keepdims=True))
    total[total == 0.0] = 1.0
    rings /= total
    return rings


def _ratio(num: pl.Expr, den: pl.Expr) -> pl.Expr:
    return pl.when(den != 0).then(num / den).otherwise(None)


def shower_shape_exprs() -> List[pl.Expr]:
    names = ["e237", "e277", "emaxs1", "e2tsts1", "ehad1", "fracs1", "weta2", "wstot"]
    col = {}
    for name in names:
        expr = pl.col(f"trig_L2_calo_{name}").cast(pl.Float64)
        # Exact match: ehad1 can be legitimately below -999.
        col[name] = pl.when(~expr.is_in(SENTINELS)).then(expr).otherwise(None)
    return [
        _ratio(col["e237"], col["e277"]).alias("reta"),
        _ratio(col["emaxs1"] - col["e2tsts1"], col["emaxs1"] + col["e2tsts1"]).alias("eratio"),
        _ratio(col["ehad1"], pl.col(ET).cast(pl.Float64)).alias("rhad1"),
        col["fracs1"].alias("fracs1"),
        col["weta2"].alias("weta2"),
        col["wstot"].alias("wstot"),
    ]


def shower_shapes(df: pl.DataFrame) -> np.ndarray:
    """(N, 6) shower shapes, NaN where a source variable is missing or a ratio is undefined."""
    return df.select(shower_shape_exprs()).fill_nan(None).to_numpy().astype(np.float64)


class FastCaloPreprocessor:
    """
    Model input: the norm1 rings followed, when `with_shapes`, by the shower shapes standardised
    with the mean and standard deviation learned in `fit`. Missing shower shapes take the mean.
    """

    def __init__(self, with_shapes: bool = True) -> None:
        self.with_shapes = with_shapes
        self.mean = np.zeros(len(SHOWER_SHAPES))
        self.std = np.ones(len(SHOWER_SHAPES))

    @property
    def n_shapes(self) -> int:
        return len(SHOWER_SHAPES) if self.with_shapes else 0

    def fit(self, df: pl.DataFrame) -> "FastCaloPreprocessor":
        if self.with_shapes:
            shapes = shower_shapes(df)
            self.mean = np.nan_to_num(np.nanmean(shapes, axis=0), nan=0.0)
            std = np.nan_to_num(np.nanstd(shapes, axis=0), nan=1.0)
            self.std = np.where(std > 0, std, 1.0)
        return self

    def transform(self, df: pl.DataFrame) -> np.ndarray:
        rings = norm1_rings(df)
        if not self.with_shapes:
            return np.ascontiguousarray(rings)
        shapes = (shower_shapes(df) - self.mean) / self.std
        shapes = np.clip(np.nan_to_num(shapes, nan=0.0), -CLIP_SIGMA, CLIP_SIGMA).astype(np.float32)
        return np.ascontiguousarray(np.concatenate([rings, shapes], axis=1))

    def fit_transform(self, df: pl.DataFrame) -> np.ndarray:
        return self.fit(df).transform(df)

    def save(self, path: str) -> None:
        with open(path, "w") as handle:
            json.dump({"with_shapes": self.with_shapes, "mean": self.mean.tolist(),
                       "std": self.std.tolist()}, handle, indent=2)

    @classmethod
    def load(cls, path: str) -> "FastCaloPreprocessor":
        with open(path) as handle:
            state = json.load(handle)
        preprocessor = cls(state["with_shapes"])
        preprocessor.mean = np.asarray(state["mean"])
        preprocessor.std = np.asarray(state["std"])
        return preprocessor
