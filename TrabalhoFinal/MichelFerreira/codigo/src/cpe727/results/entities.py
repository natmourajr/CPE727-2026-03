"""Experiment results and trained model bundles."""
from dataclasses import dataclass
from enum import Enum

from cpe727.evaluation.entities import NumericArray, RegressionMetrics
from cpe727.preprocessing.entities import Standardizer, UnitArray

HyperparameterValue = str | int | float | bool | None


class ModelBackend(str, Enum):
    """Model implementation used for training."""

    PYTORCH = "pytorch"
    XGBOOST = "xgboost"



@dataclass(frozen=True)
class Hyperparameter:
    """A named scalar model configuration value.

    Attributes:
        name: Parameter name.
        value: Parameter value.
    """

    name: str
    value: HyperparameterValue



@dataclass(frozen=True)
class TrainingStep:
    """Losses recorded at one epoch or boosting round.

    Attributes:
        iteration: Zero-based epoch or boosting round.
        train_loss: Training loss, if recorded.
        validation_loss: Validation loss, if recorded.
    """

    iteration: int
    train_loss: float | None = None
    validation_loss: float | None = None



@dataclass(frozen=True)
class TrainingHistory:
    """Training progress and optional selection metadata.

    Attributes:
        steps: Recorded epochs or boosting rounds in chronological order.
        best_iteration: Zero-based selected iteration, if available.
        duration_seconds: Total training time in seconds, if measured.
    """

    steps: tuple[TrainingStep, ...]
    best_iteration: int | None = None
    duration_seconds: float | None = None



@dataclass(frozen=True)
class PredictionResults:
    """Aligned predictions for a set of engines.

    Attributes:
        engine_ids: Engine identifiers in prediction order.
        y_true: Observed RUL values.
        y_pred: Predicted RUL values.
    """

    engine_ids: UnitArray
    y_true: NumericArray
    y_pred: NumericArray



@dataclass(frozen=True)
class EvaluationResult:
    """Metrics and optional predictions for one data split.

    Attributes:
        split: Name of the evaluated split, such as validation or test.
        metrics: Aggregate regression metrics.
        predictions: Per-engine predictions, if retained.
    """

    split: str
    metrics: RegressionMetrics
    predictions: PredictionResults | None = None



@dataclass(frozen=True)
class TuningTrial:
    """Validation metrics for one hyperparameter configuration.

    Attributes:
        hyperparameters: Configuration evaluated in this trial.
        validation_metrics: Metrics on the validation split.
    """

    hyperparameters: tuple[Hyperparameter, ...]
    validation_metrics: RegressionMetrics


@dataclass(frozen=True)
class ModelResult:
    """Experiment results shared by neural networks and XGBoost.

    Attributes:
        model_name: Human-readable model name.
        backend: Library used to train the model.
        hyperparameters: Configuration used for this run.
        history: Training losses and selection metadata.
        evaluations: Results for each evaluated split.
        pretraining_history: Optional reconstruction training history.
        tuning_trials: Validation metrics for the evaluated configurations.
        refit_history: Optional training history on all training engines.
        refit_pretraining_history: Optional reconstruction history for the final refit.
    """

    model_name: str
    backend: ModelBackend
    hyperparameters: tuple[Hyperparameter, ...]
    history: TrainingHistory
    evaluations: tuple[EvaluationResult, ...]
    pretraining_history: TrainingHistory | None = None
    tuning_trials: tuple[TuningTrial, ...] = ()
    refit_history: TrainingHistory | None = None
    refit_pretraining_history: TrainingHistory | None = None



@dataclass(frozen=True)
class TrainedModel:
    """A fitted estimator and the preprocessing needed for prediction.

    Attributes:
        estimator: Fitted PyTorch module or XGBoost regressor.
        backend: Library used to train the estimator.
        standardizer: Statistics fitted on the training data.
        window: Number of cycles expected by the estimator.
        result: Associated experiment results, if available.
    """

    estimator: object
    backend: ModelBackend
    standardizer: Standardizer
    window: int
    result: ModelResult | None = None

