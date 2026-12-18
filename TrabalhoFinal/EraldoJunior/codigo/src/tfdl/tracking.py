"""Registro das rodadas no MLflow (opcional; MLOps leve).

Cada rodada (uma pasta de results/) vira um *run* pai no experimento ``trabalho-final-dl``, com a
configuração como parâmetros e as tabelas como artefatos. Cada modelo da rodada vira um *run* filho
com as figuras de mérito do teste (média e desvio entre folds), o que permite comparar modelos e
rodadas na interface do MLflow:

    .venv/bin/mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db   # http://127.0.0.1:5000

O MLflow é importado só quando usado, então o resto do pacote não depende dele.
"""
from __future__ import annotations

import csv
import json
import os
from pathlib import Path

EXPERIMENT = "trabalho-final-dl"
DEFAULT_URI = "sqlite:///mlruns/mlflow.db"
ARTIFACTS = ("config.json", "table.md", "table_same_pd.md", "gi_summary.md", "gi_same_pd_summary.md",
             "adabn.md", "paired.md")


def _mlflow(uri):
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    import mlflow
    Path("mlruns").mkdir(exist_ok=True)
    mlflow.set_tracking_uri(uri)
    if mlflow.get_experiment_by_name(EXPERIMENT) is None:
        mlflow.create_experiment(EXPERIMENT, artifact_location=str(Path("mlruns/artifacts").resolve()))
    mlflow.set_experiment(EXPERIMENT)
    return mlflow


def _params(cfg):
    """Configuração plana: listas de arquivos viram contagem e padrão de nomes."""
    out = {}
    for k, v in cfg.items():
        if isinstance(v, list):
            out[f"{k}_n"] = len(v)
            if v and isinstance(v[0], str):
                out[f"{k}_dir"] = str(Path(v[0]).parent)
        elif v is not None:
            out[k] = v
    return out


def log_result_dir(rdir, uri=DEFAULT_URI, tags=None):
    """Registra uma pasta de resultados já pronta (config.json + table.csv)."""
    rdir = Path(rdir)
    mlflow = _mlflow(uri)
    cfg = json.loads((rdir / "config.json").read_text()) if (rdir / "config.json").exists() else {}
    rows = list(csv.DictReader(open(rdir / "table.csv"))) if (rdir / "table.csv").exists() else []
    with mlflow.start_run(run_name=rdir.name, tags={"rodada": rdir.name, **(tags or {})}):
        mlflow.log_params(_params(cfg))
        for name in ARTIFACTS:
            if (rdir / name).exists():
                mlflow.log_artifact(str(rdir / name))
        for r in rows:
            if r["split"] != "test":
                continue
            metrics = {}
            for k, v in r.items():
                if "±" in v:
                    m, s = v.split("±")
                    metrics[f"test_{k}"] = float(m)
                    metrics[f"test_{k}_sd"] = float(s)
            with mlflow.start_run(run_name=f"{rdir.name}/{r['model']}", nested=True,
                                  tags={"rodada": rdir.name, "modelo": r["model"]}):
                mlflow.log_params({"model": r["model"], "rings": cfg.get("rings", "std"),
                                   "folds": cfg.get("folds"), "inits": cfg.get("inits")})
                mlflow.log_metrics(metrics)
