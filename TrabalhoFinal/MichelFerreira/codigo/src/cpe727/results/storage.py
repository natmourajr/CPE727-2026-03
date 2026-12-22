"""Pickle persistence for experiment results and fitted models."""
from pathlib import Path
import pickle

from cpe727.results.entities import ModelResult, TrainedModel
from cpe727.results.report import write_report


def save_result(result: ModelResult, path: str | Path) -> None:
    """Save experiment results to a pickle file.

    Args:
        result: Results to serialize.
        path: Destination file. Parent directories are created if needed.
    """
    _save(result, path)
    refresh_report(Path(path).parent)


def load_result(path: str | Path) -> ModelResult:
    """Load results from a trusted pickle file.

    Args:
        path: Path to the saved results.

    Returns:
        Deserialized experiment results.

    Raises:
        TypeError: If the file does not contain a ModelResult.
    """
    result = _load(path)
    if not isinstance(result, ModelResult):
        raise TypeError("Expected a ModelResult.")
    return result


def save_model(model: TrainedModel, path: str | Path) -> None:
    """Save a fitted model and its preprocessing metadata.

    Args:
        model: Trained estimator bundle.
        path: Destination file. Parent directories are created if needed.
    """
    _save(model, path)


def load_model(path: str | Path) -> TrainedModel:
    """Load a trained model from a trusted pickle file.

    Args:
        path: Path to the saved model bundle.

    Returns:
        Fitted estimator and its preprocessing metadata.

    Raises:
        TypeError: If the file does not contain a TrainedModel.
    """
    model = _load(path)
    if not isinstance(model, TrainedModel):
        raise TypeError("Expected a TrainedModel.")
    return model


def _save(value: ModelResult | TrainedModel, path: str | Path) -> None:
    """Serialize a supported object to disk."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("wb") as stream:
        pickle.dump(value, stream, protocol=pickle.HIGHEST_PROTOCOL)


def _load(path: str | Path) -> object:
    """Deserialize a trusted file. Pickle can execute code while loading."""
    with Path(path).open("rb") as stream:
        return pickle.load(stream)


def refresh_report(directory: str | Path) -> Path:
    """Rebuild the HTML report from saved result files.

    Args:
        directory: Directory containing trusted *_result.pkl files.

    Returns:
        Path to the generated metrics.html report.
    """
    directory = Path(directory)
    results = (load_result(path) for path in sorted(directory.glob("*_result.pkl")))
    destination = directory / "metrics.html"
    write_report(results, destination)
    return destination