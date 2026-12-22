#!/usr/bin/env python
"""Importa as rodadas de results/ para o MLflow (ver src/tfdl/tracking.py).

  python scripts/log_mlflow.py                 # todas as pastas com table.csv
  python scripts/log_mlflow.py results/mu0     # só algumas
  .venv/bin/mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db

Apaga e recria o banco a cada execução (--keep para acumular), para não duplicar rodadas.
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from tfdl import tracking


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="*")
    ap.add_argument("--keep", action="store_true", help="não apaga o banco existente")
    a = ap.parse_args()
    if not a.keep and Path("mlruns").exists():
        shutil.rmtree("mlruns")
    dirs = [Path(d) for d in a.dirs] or sorted(p.parent for p in Path("results").glob("*/table.csv")
                                               if p.parent.name != "smoke")
    for d in dirs:
        tracking.log_result_dir(d)
        print(f"registrado: {d}")


if __name__ == "__main__":
    main()
