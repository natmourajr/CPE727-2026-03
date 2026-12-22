"""Regression metrics for remaining useful life predictions."""
import numpy as np

from cpe727.evaluation.entities import NumericArray, RegressionMetrics


def _errors(y_true: NumericArray, y_pred: NumericArray) -> NumericArray:
    """Validate paired observations and compute signed errors.

    Args:
        y_true: One-dimensional array of observed RUL values.
        y_pred: One-dimensional array of predicted RUL values.

    Returns:
        Prediction minus observation for each sample.

    Raises:
        ValueError: If arrays are empty, non-finite, or have incompatible shapes.
    """
    actual = np.asarray(y_true, dtype=np.float64)
    predicted = np.asarray(y_pred, dtype=np.float64)
    if actual.ndim != 1 or actual.shape != predicted.shape or actual.size == 0:
        raise ValueError("Values must be nonempty vectors of equal length.")
    if not np.isfinite(actual).all() or not np.isfinite(predicted).all():
        raise ValueError("Values must be finite.")
    return predicted - actual


def rmse(y_true: NumericArray, y_pred: NumericArray) -> float:
    """Compute root mean squared error.

    Args:
        y_true: Observed RUL values.
        y_pred: Predicted RUL values in the same order.

    Returns:
        Root mean squared error.

    Notes:
        Formula: sqrt(sum(error**2) / n), where error = prediction - observation
        and n is the number of samples.
    Raises:
        ValueError: If inputs are not finite, nonempty vectors of equal length.
    """
    error = _errors(y_true, y_pred)
    return float(np.sqrt(np.mean(error ** 2)))


def mae(y_true: NumericArray, y_pred: NumericArray) -> float:
    """Compute mean absolute error.

    Args:
        y_true: Observed RUL values.
        y_pred: Predicted RUL values in the same order.

    Returns:
        Mean absolute error.

    Notes:
        Formula: sum(abs(error)) / n, where error = prediction - observation
        and n is the number of samples.
    Raises:
        ValueError: If inputs are not finite, nonempty vectors of equal length.
    """
    return float(np.mean(np.abs(_errors(y_true, y_pred))))


def asymmetric_score(y_true: NumericArray, y_pred: NumericArray) -> float:
    """Compute the NASA asymmetric RUL score.

    Args:
        y_true: Observed RUL values.
        y_pred: Predicted RUL values in the same order.

    Returns:
        Sum of exponential penalties for all samples.

    Notes:
        For error = prediction - observation, each penalty is
        exp(-error / 13) - 1 when error < 0, or exp(error / 10) - 1
        otherwise. The score sums these penalties and therefore depends
        on the number of samples. Overprediction receives a steeper penalty.
        See Saxena et al. (2008), Damage Propagation Modeling for Aircraft
        Engine Run-to-Failure Simulation, DOI: 10.1109/PHM.2008.4711414.
    Raises:
        ValueError: If inputs are not finite, nonempty vectors of equal length.
    """
    error = _errors(y_true, y_pred)
    exponent = np.where(error < 0, -error / 13.0, error / 10.0)
    return float(np.expm1(exponent).sum())


def regression_metrics(y_true: NumericArray, y_pred: NumericArray) -> RegressionMetrics:
    """Compute the standard RUL regression metrics.

    Args:
        y_true: Observed RUL values.
        y_pred: Predicted RUL values in the same order.

    Returns:
        Dataclass containing RMSE, MAE, and the asymmetric score.

    Raises:
        ValueError: If inputs are not finite, nonempty vectors of equal length.
    """
    return RegressionMetrics(
        rmse=rmse(y_true, y_pred),
        mae=mae(y_true, y_pred),
        score=asymmetric_score(y_true, y_pred),
    )
