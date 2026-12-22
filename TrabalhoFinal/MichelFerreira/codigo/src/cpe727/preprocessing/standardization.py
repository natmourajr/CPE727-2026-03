"""Fit feature standardization on training trajectories."""
import numpy as np

from cpe727.preprocessing.entities import FloatArray, Standardizer


def fit_standardizer(train: FloatArray, columns: tuple[int, ...] | None = None) -> Standardizer:
    """Fit feature statistics using training cycles only.

    Args:
        train: C-MAPSS rows with engine ID and cycle in the first two columns.
        columns: Optional zero-based column indices in the original rows.

    Returns:
        Standardizer for the remaining feature columns.
    """
    if columns is not None and (not columns or len(set(columns)) != len(columns)
                                or min(columns) < 1 or max(columns) >= train.shape[1]):
        raise ValueError("Columns must be unique valid feature indices, excluding engine ID.")
    features = train[:, columns] if columns is not None else train[:, 2:]
    mean = features.mean(axis=0)
    std = features.std(axis=0)
    std = np.where(std < 1e-8, 1.0, std)
    return Standardizer(mean=mean, std=std, columns=columns)
