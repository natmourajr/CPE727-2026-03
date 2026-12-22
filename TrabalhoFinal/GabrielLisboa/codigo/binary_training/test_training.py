import numpy as np
import torch
import torch.nn as nn

from binary_training import RunPaths, TrainingConfig, evaluate, max_sp_index, sp_index, train_one


def test_sp_index():
    assert sp_index(1.0, 0.0) == 1.0
    scores = torch.tensor([0.9, 0.8, 0.3, 0.1])
    targets = torch.tensor([1, 1, 0, 0])
    assert float(max_sp_index(scores, targets)) == 1.0


def test_train_and_evaluate(tmp_path):
    rng = np.random.default_rng(0)
    y = (rng.random(400) < 0.3).astype(np.float32)
    X = (rng.normal(size=(400, 4)) + y[:, None]).astype(np.float32)
    cfg = TrainingConfig(max_epochs=3, batch_size=64, n_splits=2, n_inits=1, accelerator="cpu")
    paths = RunPaths(str(tmp_path))

    def build():
        return nn.Sequential(nn.Linear(4, 3), nn.ReLU(), nn.Linear(3, 1))

    for fold in (1, 2):
        train_one(build, X, y, fold, 1, cfg, paths)
    long = evaluate(build, X, y, paths, {"tight": 0.9})
    assert len(long) == 2
    assert (abs(long.pd - 0.9) < 0.05).all()
