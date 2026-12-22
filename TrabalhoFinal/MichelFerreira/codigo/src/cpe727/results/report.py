"""Standalone HTML reports for saved model results."""
from collections.abc import Iterable
from html import escape
from pathlib import Path

from cpe727.results.entities import ModelResult, TrainingHistory


def write_report(results: Iterable[ModelResult], path: str | Path) -> None:
    """Write a self-contained HTML report with metrics and training histories.

    Args:
        results: Model results to include in the report.
        path: Destination HTML file.
    """
    records = sorted(results, key=lambda result: result.model_name.lower())
    rows = []
    sections = []
    for result in records:
        name = escape(result.model_name)
        for evaluation in result.evaluations:
            metrics = evaluation.metrics
            count = len(evaluation.predictions.y_true) if evaluation.predictions is not None else "—"
            rows.append(
                f"<tr><td>{name}</td><td>{escape(evaluation.split)}</td><td>{count}</td>"
                f"<td>{metrics.rmse:.6f}</td><td>{metrics.mae:.6f}</td>"
                f"<td>{metrics.score:.6f}</td></tr>"
            )
        parameters = "".join(
            f"<li>{escape(parameter.name)} = {escape(str(parameter.value))}</li>"
            for parameter in result.hyperparameters
        )
        histories = _history("Treinamento", result.history)
        if result.pretraining_history is not None:
            histories += _history("Pré-treinamento", result.pretraining_history)
        if result.refit_history is not None:
            histories += _history("Reajuste final", result.refit_history)
        if result.refit_pretraining_history is not None:
            histories += _history("Pré-treinamento do reajuste", result.refit_pretraining_history)
        predictions = ""
        for evaluation in result.evaluations:
            if evaluation.split != "test" or evaluation.predictions is None:
                continue
            values = evaluation.predictions
            prediction_rows = "".join(
                f"<tr><td>{int(engine)}</td><td>{float(actual):.6f}</td>"
                f"<td>{float(predicted):.6f}</td></tr>"
                for engine, actual, predicted in zip(values.engine_ids, values.y_true, values.y_pred)
            )
            predictions += (
                "<details><summary>Previsões do teste</summary><table>"
                "<tr><th>Motor</th><th>RUL real</th><th>RUL prevista</th></tr>"
                f"{prediction_rows}</table></details>"
            )
        trials = ""
        if result.tuning_trials:
            trial_rows = []
            for trial in result.tuning_trials:
                config = ", ".join(
                    f"{escape(p.name)}={escape(str(p.value))}" for p in trial.hyperparameters
                )
                metrics = trial.validation_metrics
                trial_rows.append(
                    f"<tr><td>{config}</td><td>{metrics.rmse:.6f}</td>"
                    f"<td>{metrics.mae:.6f}</td><td>{metrics.score:.6f}</td></tr>"
                )
            trials = (
                "<details><summary>Busca de hiperparâmetros</summary><table>"
                "<tr><th>Configuração</th><th>RMSE</th><th>MAE</th><th>Score NASA</th></tr>"
                + "".join(trial_rows) + "</table></details>"
            )
        sections.append(
            f"<section><h2>{name}</h2><h3>Hiperparâmetros</h3><ul>{parameters}</ul>"
            f"{trials}{histories}{predictions}</section>"
        )
    document = """<!doctype html>
<html lang="pt-BR"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Resultados de RUL</title>
<style>
body{font:16px system-ui,sans-serif;max-width:1050px;margin:2rem auto;padding:0 1rem;color:#182334}
table{border-collapse:collapse;margin:1rem 0;width:100%}th,td{border:1px solid #d6dce5;padding:.45rem;text-align:right}
th{background:#edf2f7}section{border-top:1px solid #d6dce5;margin-top:2rem}summary{cursor:pointer;padding:.5rem 0}
</style></head><body><h1>Resultados de predição de RUL</h1>
<h2>Métricas</h2><table><thead><tr><th>Modelo</th><th>Partição</th><th>Amostras</th>
<th>RMSE</th><th>MAE</th><th>Score NASA</th></tr></thead><tbody>
""" + "".join(rows) + "</tbody></table>" + "".join(sections) + "</body></html>"
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(document, encoding="utf-8")
    temporary.replace(destination)


def _history(title: str, history: TrainingHistory) -> str:
    """Render losses and selection metadata for a training stage."""
    rows = "".join(
        f"<tr><td>{step.iteration}</td><td>{_number(step.train_loss)}</td>"
        f"<td>{_number(step.validation_loss)}</td></tr>"
        for step in history.steps
    )
    return (
        f"<details><summary>{escape(title)} · melhor iteração: "
        f"{_number(history.best_iteration)} · segundos: {_number(history.duration_seconds)}</summary>"
        "<table><tr><th>Iteração</th><th>Treino</th><th>Validação</th></tr>"
        f"{rows}</table></details>"
    )


def _number(value: float | int | None) -> str:
    """Format optional numeric values for the report."""
    return "—" if value is None else f"{value:.6f}"
