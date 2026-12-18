import glob
import json
import logging
import os
import time
from typing import Callable, Dict, Optional

import numpy as np
import pandas as pd
import polars as pl
import torch
import torch.nn as nn

from binary_training.kfold import RunPaths
from binary_training.metrics import auc, operating_points
from binary_training.module import BinaryClassifier

logger = logging.getLogger(__name__)

INFERENCE_BATCH = 8192

# Events timed for the batched throughput and calls timed for the single-event latency.
COST_ROWS = 50_000
COST_CALLS = 200


def best_inits(paths: RunPaths) -> Dict[int, Dict]:
    """Sidecar of the initialisation with the highest validation SP of each fold."""
    candidates: Dict[int, list] = {}
    for path in sorted(glob.glob(os.path.join(paths.root, "checkpoints", "fold_*_init_*.json"))):
        with open(path) as handle:
            info = json.load(handle)
        candidates.setdefault(info["fold"], []).append(info)
    return {fold: max(infos, key=lambda info: info["best_score"]) for fold, infos in sorted(candidates.items())}


def load_model(build_network: Callable[[], nn.Module], paths: RunPaths, info: Dict) -> BinaryClassifier:
    model = BinaryClassifier(build_network(), pos_weight=info["pos_weight"])
    state = torch.load(paths.checkpoint(info["fold"], info["init"]), map_location="cpu", weights_only=False)
    model.load_state_dict(state["state_dict"])
    return model.eval()


def predict(model: BinaryClassifier, X: np.ndarray, batch_size: int = INFERENCE_BATCH) -> np.ndarray:
    outputs = []
    with torch.no_grad():
        for start in range(0, len(X), batch_size):
            chunk = torch.as_tensor(X[start:start + batch_size], dtype=torch.float32)
            outputs.append(model.predict_scores(chunk).numpy())
    return np.concatenate(outputs)


def measure_cost(model: BinaryClassifier, X: np.ndarray) -> Dict[str, float]:
    """
    Trainable parameters, batched throughput (microseconds per event, INFERENCE_BATCH events
    per call) and single-event latency (median milliseconds per call) on the CPU.
    """
    rows = X[:COST_ROWS]
    with torch.no_grad():
        predict(model, rows[:INFERENCE_BATCH])
        start = time.perf_counter()
        predict(model, rows)
        per_event_us = (time.perf_counter() - start) / len(rows) * 1e6

        one = torch.as_tensor(rows[:1], dtype=torch.float32)
        for _ in range(20):
            model.predict_scores(one)
        latencies = []
        for _ in range(COST_CALLS):
            start = time.perf_counter()
            model.predict_scores(one)
            latencies.append((time.perf_counter() - start) * 1e3)
    return {
        "n_params": int(sum(p.numel() for p in model.parameters() if p.requires_grad)),
        "inference_us_per_event": float(per_event_us),
        "latency_ms": float(np.median(latencies)),
    }


def evaluate(build_network: Callable[[], nn.Module], X: np.ndarray, y: np.ndarray, paths: RunPaths,
             targets: Dict[str, float], extra: Optional[Dict[str, np.ndarray]] = None) -> pd.DataFrame:
    """
    Scores every event with the best initialisation of each fold and computes the figures of
    merit over that fold's validation events. Writes the scores, the computational cost, the
    long table (one row per fold and operating point) and the best model over folds and
    initialisations by validation SP.
    """
    infos = best_inits(paths)
    if not infos:
        raise FileNotFoundError(f"No trained model under '{paths.root}'.")
    os.makedirs(os.path.dirname(paths.scores(1)), exist_ok=True)

    rows = []
    for fold, info in infos.items():
        if len(y) != info["n_train"] + info["n_val"]:
            raise ValueError(f"The region has {len(y)} events, but fold {fold} was trained on "
                             f"{info['n_train'] + info['n_val']}.")
        model = load_model(build_network, paths, info)
        y_score = predict(model, X)
        val = np.zeros(len(y), dtype=bool)
        val[np.load(paths.val_indices(fold))] = True
        pl.DataFrame({"y_true": y, "y_score": y_score, "in_sample": ~val, **(extra or {})}) \
            .write_parquet(paths.scores(fold))

        cost = measure_cost(model, X)
        with open(paths.cost(fold), "w") as handle:
            json.dump(cost, handle, indent=2)

        y_val, s_val = y[val], y_score[val]
        fold_metrics = {"auc_roc": auc(y_val, s_val), "n_signal": int((y_val == 1).sum()),
                        "n_background": int((y_val == 0).sum()), "val_sp": info["best_score"]}
        for point in operating_points(y_val, s_val, targets):
            rows.append({"fold": fold, "init": info["init"], **point, **fold_metrics, **cost})
            logger.info("fold %d %-10s PD=%.4f FA=%.4f SP=%.4f", fold, point["operating_point"],
                        point["pd"], point["fa"], point["sp"])

    long = pd.DataFrame(rows)
    long.to_csv(paths.folds_long, index=False)

    best = max(infos.values(), key=lambda info: info["best_score"])
    with open(paths.best_model, "w") as handle:
        json.dump(best, handle, indent=2)
    logger.info("best model: fold %d, init %d (val_sp=%.6f)", best["fold"], best["init"], best["best_score"])
    return long
