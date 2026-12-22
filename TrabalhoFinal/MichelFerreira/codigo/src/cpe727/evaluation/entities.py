"""Data structures for regression evaluation."""
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

NumericArray = NDArray[np.floating]


@dataclass(frozen=True)
class RegressionMetrics:
    """Scalar evaluation metrics for a set of RUL predictions.

    Attributes:
        rmse: Root mean squared error.
        mae: Mean absolute error.
        score: Sum of NASA asymmetric penalties.
    """

    rmse: float
    mae: float
    score: float

