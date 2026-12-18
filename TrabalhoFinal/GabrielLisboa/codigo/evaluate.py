"""
Evaluates one model in one region with the best initialisation of each fold and writes the
figures of merit at each operating point.

    python evaluate.py --model ftt --region crack
"""

import argparse

from binary_training import evaluate
from common import MODELS, load_config, load_inputs, network_builder, run_paths, setup_logging
from fastcalo_loader import FastCaloPreprocessor


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, choices=MODELS)
    parser.add_argument("--region", required=True, choices=["barrel", "crack"])
    parser.add_argument("--config", default=None)
    parser.add_argument("--data-path", default=None)
    args = parser.parse_args()
    setup_logging()

    cfg = load_config(args.config) if args.config else load_config()
    paths = run_paths(cfg, args.model, args.region)
    preprocessor = FastCaloPreprocessor.load(paths.preprocessor)
    X, y, extra, _ = load_inputs(cfg, args.model, args.region, preprocessor, args.data_path)
    evaluate(network_builder(args.model), X, y, paths, cfg["operating_points"], extra)


if __name__ == "__main__":
    main()
