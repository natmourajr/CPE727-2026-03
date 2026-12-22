"""Data structures for C-MAPSS preprocessing."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
WindowArray = NDArray[np.float32]
UnitArray = NDArray[np.int64]


@dataclass(frozen=True)
class Standardizer:
    """Training statistics used to standardize feature columns.

    Attributes:
        mean: Mean of each feature, excluding engine ID and cycle.
        std: Standard deviation of each feature, with near-zero values set to one.
    """

    mean: FloatArray
    std: FloatArray
    columns: tuple[int, ...] | None = None

    def transform_rows(self, rows: FloatArray) -> FloatArray:
        """Select and standardize attributes from complete C-MAPSS rows.

        Args:
            rows: Matrix containing engine ID, cycle and sensor columns.

        Returns:
            Standardized attributes in the fitted column order.
        """
        features = rows[:, self.columns] if self.columns is not None else rows[:, 2:]
        return self.transform(features)

    def transform(self, features: FloatArray) -> FloatArray:
        """Standardize features using the stored statistics.

        Args:
            features: Matrix with one row per cycle.

        Returns:
            Standardized features with the same shape.
        """
        return (features - self.mean) / self.std



@dataclass(frozen=True)
class WindowedData:
    """Temporal windows and their aligned targets and engine IDs.

    Attributes:
        windows: Input tensor of shape (samples, cycles, features).
        targets: RUL values of shape (samples,).
        engine_ids: Engine IDs of shape (samples,).
    """

    windows: WindowArray
    targets: WindowArray
    engine_ids: UnitArray



@dataclass(frozen=True)
class DatasetFiles:
    """Paths to the files of one C-MAPSS subset.

    Attributes:
        train: Training trajectories.
        test: Truncated test trajectories.
        rul: Official RUL targets for the test engines.
    """

    train: Path
    test: Path
    rul: Path
