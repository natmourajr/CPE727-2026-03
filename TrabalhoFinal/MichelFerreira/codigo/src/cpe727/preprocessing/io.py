"""Read C-MAPSS trajectory files."""
from pathlib import Path

import numpy as np

from cpe727.preprocessing.entities import FloatArray


def load_cycles(path: str | Path) -> FloatArray:
    """Load a C-MAPSS file in its original column order.

    Args:
        path: Path to the whitespace-delimited data file.

    Returns:
        Array of shape (n_cycles, 26).

    Raises:
        ValueError: If the file does not contain 26 columns.
        OSError: If the file cannot be opened.
    """
    data = np.loadtxt(path, ndmin=2, dtype=np.float64)
    if data.shape[1] != 26:
        raise ValueError(f"{path}: expected 26 columns, received {data.shape[1]}")
    return data
