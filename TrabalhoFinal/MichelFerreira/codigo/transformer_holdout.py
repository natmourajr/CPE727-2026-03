"""Repeat Transformer training on the five FD001 holdout splits."""
import json
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
from statistics import mean, stdev
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from cpe727.preprocessing import load_cycles, fit_standardizer, make_windows
from cpe727.evaluation.metrics import regression_metrics
from cpe727.models.transformer import TransformerRegressor

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "resultados" / "holdout_runs"
OUT.mkdir(parents=True, exist_ok=True)
SEEDS = (42, 43, 44, 45, 46)
SENSORS = (2, 3, 4, 7, 8, 9, 11, 12, 13, 14, 15, 17, 20, 21)
COLUMNS = (1, 2, 3, 4) + tuple(4 + s for s in SENSORS)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.set_num_threads(4)

def batches(data, shuffle=False):
    return DataLoader(TensorDataset(torch.from_numpy(data.windows),
                                    torch.from_numpy(data.targets)),
                      batch_size=128, shuffle=shuffle)

def predict(model, data):
    model.eval()
    with torch.no_grad():
        return np.concatenate([model(x.to(DEVICE)).cpu().numpy()
                               for x, _ in batches(data)])

def fit(model, train, validation):
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.MSELoss()
    best_loss = float("inf")
    history = []
    for epoch in range(15):
        scores = []
        for data, training in ((train, True), (validation, False)):
            model.train(training)
            total, count = 0., 0
            with torch.set_grad_enabled(training):
                for x, y in batches(data, shuffle=training):
                    x, y = x.to(DEVICE), y.to(DEVICE)
                    if training:
                        optimizer.zero_grad()
                    loss = criterion(model(x), y)
                    if training:
                        loss.backward()
                        optimizer.step()
                    total += loss.item() * len(x)
                    count += len(x)
            scores.append(total / count)
        history.append({"epoch": epoch, "train_loss": scores[0], "validation_loss": scores[1]})
        if scores[1] < best_loss:
            best_loss, best_epoch = scores[1], epoch
            state = deepcopy(model.state_dict())
        print(f"epoch {epoch+1}/15 validation MSE {scores[1]:.4f}", flush=True)
    model.load_state_dict(state)
    return best_epoch, history

def main():
    rows = load_cycles(ROOT / "dados" / "train_FD001.txt")
    test_rows = load_cycles(ROOT / "dados" / "test_FD001.txt")
    test_rul = np.loadtxt(ROOT / "dados" / "RUL_FD001.txt", dtype=np.float32, ndmin=1)
    units = np.unique(rows[:, 0])
    results = []
    for seed in SEEDS:
        path = OUT / f"transformer_split_{seed}.json"
        if path.exists():
            results.append(json.loads(path.read_text(encoding="utf-8")))
            print("Already saved", seed, flush=True)
            continue
        validation_ids = np.random.default_rng(seed).choice(units, size=len(units)//5, replace=False)
        mask = np.isin(rows[:, 0], validation_ids)
        scaler = fit_standardizer(rows[~mask], columns=COLUMNS)
        train = make_windows(rows[~mask], scaler, 30, cap=125)
        validation = make_windows(rows[mask], scaler, 30, cap=125)
        test = make_windows(test_rows, scaler, 30, targets=test_rul)
        torch.manual_seed(42)
        print("Training Transformer split", seed, "on", DEVICE, flush=True)
        start = perf_counter()
        model = TransformerRegressor(train.windows.shape[2], 30, 64, 4, 2).to(DEVICE)
        best_epoch, history = fit(model, train, validation)
        seconds = perf_counter() - start
        vp, tp = predict(model, validation), predict(model, test)
        result = {
            "model": "transformer", "split_seed": seed, "initialization_seed": 42,
            "train_engines": list(map(int, np.unique(train.engine_ids))),
            "validation_engines": list(map(int, np.unique(validation.engine_ids))),
            "best_iteration": best_epoch, "training_seconds": seconds,
            "validation": asdict(regression_metrics(validation.targets, vp)),
            "test": asdict(regression_metrics(test.targets, tp)),
            "history": history,
        }
        np.savez_compressed(OUT / f"transformer_split_{seed}_predictions.npz",
                            validation_engine_ids=validation.engine_ids,
                            validation_true=validation.targets, validation_pred=vp,
                            test_engine_ids=test.engine_ids, test_true=test.targets, test_pred=tp)
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps(result, indent=2), encoding="utf-8")
        temp.replace(path)
        results.append(result)
        print("Saved", seed, result["test"], f"{seconds:.1f}s", flush=True)
    summary = {"executions": len(results), "test": {}}
    for key in ("rmse", "mae", "score"):
        values = [r["test"][key] for r in results]
        summary["test"][key] = {"mean": mean(values), "sample_std": stdev(values)}
    times = [r["training_seconds"] for r in results]
    summary["training_seconds"] = {"mean": mean(times), "sample_std": stdev(times)}
    (OUT.parent / "transformer_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)

if __name__ == "__main__":
    main()
