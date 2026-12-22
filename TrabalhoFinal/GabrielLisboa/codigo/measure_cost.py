"""
Measures the inference cost of the best initialisation of every fold, for all models and
regions, in a single session: three rounds interleaved between the models, keeping the median
of each fold. Updates the cost files and the cost columns of each folds_long.csv.

    python measure_cost.py
"""

import argparse
import json
import logging

import numpy as np
import pandas as pd

from binary_training import best_inits, load_model, measure_cost
from common import MODELS, load_config, load_inputs, network_builder, run_paths, setup_logging
from fastcalo_loader import FastCaloPreprocessor

COST_COLUMNS = ["n_params", "inference_us_per_event", "latency_ms"]

logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=None)
    parser.add_argument("--data-path", default=None)
    parser.add_argument("--rounds", type=int, default=3)
    args = parser.parse_args()
    setup_logging()
    cfg = load_config(args.config) if args.config else load_config()

    runs = []
    for model in MODELS:
        for region in cfg["regions"]:
            paths = run_paths(cfg, model, region)
            preprocessor = FastCaloPreprocessor.load(paths.preprocessor)
            X, _, _, _ = load_inputs(cfg, model, region, preprocessor, args.data_path)
            build = network_builder(model)
            folds = {fold: load_model(build, paths, info) for fold, info in best_inits(paths).items()}
            runs.append((model, region, paths, X, folds))

    measured = {}
    for round_ in range(args.rounds):
        logger.info("round %d/%d", round_ + 1, args.rounds)
        for model, region, _, X, folds in runs:
            for fold, net in folds.items():
                measured.setdefault((model, region, fold), []).append(measure_cost(net, X))

    for model, region, paths, _, folds in runs:
        long = pd.read_csv(paths.folds_long)
        for fold in folds:
            rounds = measured[(model, region, fold)]
            cost = {"n_params": rounds[0]["n_params"],
                    "inference_us_per_event": float(np.median([r["inference_us_per_event"] for r in rounds])),
                    "latency_ms": float(np.median([r["latency_ms"] for r in rounds]))}
            with open(paths.cost(fold), "w") as handle:
                json.dump(cost, handle, indent=2)
            for column in COST_COLUMNS:
                long.loc[long.fold == fold, column] = cost[column]
        long.to_csv(paths.folds_long, index=False)
        logger.info("%s/%s: %.3f us/event, %.4f ms/event", model, region,
                    long.inference_us_per_event.mean(), long.latency_ms.mean())


if __name__ == "__main__":
    main()
