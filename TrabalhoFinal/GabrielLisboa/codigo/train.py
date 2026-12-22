"""
Trains one model in one region, every (fold, init) by default. Trainings that already have a
sidecar are skipped unless --force is given.

    python train.py --model ftt --region crack
    python train.py --model mlp --region barrel --fold 3 --init 1
"""

import argparse
import logging
import os

from binary_training import train_one
from common import MODELS, load_config, load_inputs, network_builder, run_paths, setup_logging, training_config

logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, choices=MODELS)
    parser.add_argument("--region", required=True, choices=["barrel", "crack"])
    parser.add_argument("--fold", type=int, help="1-indexed; all folds if omitted")
    parser.add_argument("--init", type=int, help="1-indexed; all initialisations if omitted")
    parser.add_argument("--config", default=None)
    parser.add_argument("--data-path", default=None)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    setup_logging()

    cfg = load_config(args.config) if args.config else load_config()
    training = training_config(cfg, args.model)
    paths = run_paths(cfg, args.model, args.region)
    folds = [args.fold] if args.fold else range(1, training.n_splits + 1)
    inits = [args.init] if args.init else range(1, training.n_inits + 1)
    todo = [(f, i) for f in folds for i in inits if args.force or not os.path.exists(paths.sidecar(f, i))]
    if not todo:
        logger.info("%s/%s: nothing to train", args.model, args.region)
        return

    X, y, _, preprocessor = load_inputs(cfg, args.model, args.region, data_path=args.data_path)
    logger.info("%s/%s: %d events (%d signal), %d features", args.model, args.region, len(y), int(y.sum()), X.shape[1])
    os.makedirs(paths.root, exist_ok=True)
    preprocessor.save(paths.preprocessor)

    build = network_builder(args.model)
    for fold, init in todo:
        logger.info("%s/%s: fold %d, init %d", args.model, args.region, fold, init)
        train_one(build, X, y, fold, init, training, paths)


if __name__ == "__main__":
    main()
