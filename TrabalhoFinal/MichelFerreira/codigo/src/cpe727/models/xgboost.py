"""XGBoost baseline for flattened temporal windows."""
from __future__ import annotations

import numpy as np

from typing import TYPE_CHECKING, Any

from numpy.typing import NDArray

if TYPE_CHECKING:
    from xgboost import XGBRegressor


def make_xgboost(**parameters: Any) -> XGBRegressor:
    """Create an XGBoost regressor with a squared-error objective.

    Args:
        **parameters: Additional XGBRegressor parameters. The objective is
            fixed to reg:squarederror and must not be provided here.

    Returns:
        Configured XGBRegressor instance.

    Raises:
        ImportError: If XGBoost is not installed.
    """
    from xgboost import XGBRegressor

    return XGBRegressor(objective="reg:squarederror", **parameters)


def flatten_windows(windows: NDArray[np.float32]) -> NDArray[np.float32]:
    """Flatten temporal windows while preserving feature order.

    Args:
        windows: Array of shape (batch, cycles, features).

    Returns:
        Array of shape (batch, cycles * features).
    """
    return windows.reshape(len(windows), -1)
