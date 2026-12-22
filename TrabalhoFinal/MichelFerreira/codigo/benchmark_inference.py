"""Benchmark CPU inference on the 100 official FD001 test trajectories."""
import csv
import json
import platform
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch
from cpe727.preprocessing import load_cycles, make_windows
from cpe727.results import load_model
from cpe727.results.entities import ModelBackend

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "resultados"
OUT = RESULTS / "inference_benchmark"
OUT.mkdir(exist_ok=True)
torch.set_num_threads(4)

def predict(bundle, windows):
    if bundle.backend == ModelBackend.XGBOOST:
        return bundle.estimator.predict(windows.reshape(len(windows), -1))
    with torch.inference_mode():
        return bundle.estimator(torch.from_numpy(windows)).cpu().numpy()

def main():
    rows = load_cycles(ROOT / "dados" / "test_FD001.txt")
    units = np.unique(rows[:, 0])
    trajectories = [rows[rows[:, 0] == unit] for unit in units]
    paths = [(name, RESULTS / f"{name}.pkl") for name in
             ("xgboost", "cnn", "lstm", "transformer", "autoencoder")]
    paths.append(("autoencoder_mlp", RESULTS / "autoencoder_heads" / "autoencoder_mlp_split_42.pkl"))
    records, metadata = [], {}
    rng = np.random.default_rng(42)
    for name, path in paths:
        bundle = load_model(path)
        if bundle.backend == ModelBackend.XGBOOST:
            bundle.estimator.set_params(n_jobs=4)
        else:
            bundle.estimator.cpu().eval()
        def prepare(data, n):
            return make_windows(data, bundle.standardizer, bundle.window,
                                targets=np.zeros(n, dtype=np.float32)).windows
        batch = prepare(rows, len(units))
        singles = [np.ascontiguousarray(batch[i:i+1]) for i in range(len(units))]
        expected = predict(bundle, batch)
        actual = np.concatenate([predict(bundle, x) for x in singles])
        if not np.allclose(expected, actual, atol=1e-3, rtol=1e-4):
            raise ValueError(f"Batch and single predictions differ for {name}")
        for _ in range(5):
            predict(bundle, batch)
            predict(bundle, singles[0])
            predict(bundle, prepare(trajectories[0], 1))
        def measure(mode, size, repeat, engine, fn):
            start = perf_counter_ns()
            fn()
            elapsed = (perf_counter_ns() - start) / 1e6
            records.append(dict(model=name, mode=mode, batch_size=size, repeat=repeat,
                                engine=engine, milliseconds=elapsed))
        for repeat in range(5):
            for i in rng.permutation(len(units)):
                i = int(i)
                measure("model_only", 1, repeat, int(units[i]), lambda: predict(bundle, singles[i]))
                measure("end_to_end", 1, repeat, int(units[i]),
                        lambda: predict(bundle, prepare(trajectories[i], 1)))
        for repeat in range(20):
            measure("model_only", len(units), repeat, "", lambda: predict(bundle, batch))
            measure("preprocessing", len(units), repeat, "", lambda: prepare(rows, len(units)))
            measure("end_to_end", len(units), repeat, "",
                    lambda: predict(bundle, prepare(rows, len(units))))
        metadata[name] = str(path.relative_to(ROOT))
        print("Measured", name, flush=True)
    summary = {}
    for name, _ in paths:
        summary[name] = {}
        for mode, size in (("model_only", 1), ("end_to_end", 1),
                           ("model_only", len(units)), ("preprocessing", len(units)),
                           ("end_to_end", len(units))):
            values = np.array([r["milliseconds"] for r in records if r["model"] == name
                               and r["mode"] == mode and r["batch_size"] == size])
            summary[name][f"{mode}_batch_{size}"] = {
                "n": len(values), "median_ms": float(np.median(values)),
                "p95_ms": float(np.percentile(values, 95)),
                "engines_per_second_at_median": float(size * 1000 / np.median(values))}
    info = {"hardware": platform.processor(), "platform": platform.platform(),
            "torch_version": torch.__version__, "torch_threads": torch.get_num_threads(),
            "device": "cpu", "engines": len(units), "warmup": 5,
            "single_repeats": 5, "batch_repeats": 20, "models": metadata,
            "notes": "Single-engine trajectories are pre-grouped. End-to-end includes window preparation and standardization. Batch preparation includes grouping. Saved models differ from the repeated holdout fits.",
            "results": summary}
    with (OUT / "timings.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    (OUT / "summary.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)

if __name__ == "__main__":
    main()
