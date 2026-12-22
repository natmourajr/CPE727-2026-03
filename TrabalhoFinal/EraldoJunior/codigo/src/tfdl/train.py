"""Treino com validação cruzada, no protocolo do Micael (tese p. 79–80, 88).

- Conjunto de teste separado por evento (StratifiedGroupKFold, 1/5 dos eventos), nunca usado no treino.
- No restante, k-fold estratificado por evento (k=5). Em cada fold: treino nos k-1, parada no SP
  máximo do fold de validação, várias inicializações e fica a de melhor SP.
- Limiares calibrados no fold de validação para P_D = 90/95/99 % e aplicados no teste.
- Resultado por fold → média ± desvio entre folds.
"""
from __future__ import annotations

import copy

import numpy as np
import torch
from sklearn.model_selection import StratifiedGroupKFold
from torch import nn

from . import metrics
from .models import AE_VARIANTS, MODELS, TRAIN_CFG, AEClassifier, AutoEncoder, predict


def split_test(y, groups, seed=0, n=5):
    """Separa ~1/n dos eventos para teste, estratificado. Devolve (idx_dev, idx_test)."""
    skf = StratifiedGroupKFold(n_splits=n, shuffle=True, random_state=seed)
    dev, test = next(skf.split(np.zeros(len(y)), y, groups))
    return dev, test


def _batches(n, batch, rng):
    idx = rng.permutation(n)
    for i in range(0, n, batch):
        yield idx[i:i + batch]


def fit_classifier(model, Xtr, ytr, Xval, yval, lr=1e-3, weight_decay=0.0,
                   max_epochs=300, patience=25, batch=1024, seed=0, verbose=False, on_epoch=None):
    """Adam + BCE com peso de classe; para no SP máximo de validação (early stopping).

    on_epoch(época, modelo, SP_val): chamado ao fim de cada época, depois da validação (curvas de aprendizado). O padrão (None) não chama nada.
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=lr, weight_decay=weight_decay)
    pos_weight = torch.tensor((ytr == 0).sum() / max((ytr == 1).sum(), 1), dtype=torch.float32)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    Xt, yt = torch.as_tensor(Xtr), torch.as_tensor(ytr, dtype=torch.float32)
    best, best_state, wait, history = -1.0, None, 0, []
    for epoch in range(max_epochs):
        model.train()
        for b in _batches(len(Xt), batch, rng):
            opt.zero_grad()
            loss = loss_fn(model(Xt[b]), yt[b])
            loss.backward()
            opt.step()
        s_val = predict(model, Xval)
        sp = metrics.max_sp(s_val, yval)
        history.append(sp)
        if on_epoch is not None:
            on_epoch(epoch, model, sp)
        if np.isfinite(s_val).all() and sp > best + 1e-5:
            best, best_state, wait = sp, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= patience:
                break
        if verbose and epoch % 20 == 0:
            print(f"  época {epoch:4d}  SP_val={sp:.4f}")
    if best_state is None:
        raise RuntimeError("fit_classifier: nenhuma época deu score finito na validação "
                           "(treino divergiu, entrada com NaN ou max_epochs = 0)")
    model.load_state_dict(best_state)
    return model, best, history


def fit_autoencoder(Xtr, Xval, latent=8, lr=1e-3, max_epochs=300, patience=20, batch=1024, seed=0,
                    hidden=(64, 32)):
    """Pré-treino não supervisionado (MSE de reconstrução), parada na perda de validação.

    hidden: larguras do encoder (o padrão é o AutoEncoder da tabela do trabalho).
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    ae = AutoEncoder(Xtr.shape[1], latent, hidden)
    opt = torch.optim.Adam(ae.parameters(), lr=lr)
    Xt, Xv = torch.as_tensor(Xtr), torch.as_tensor(Xval)
    best, best_state, wait = np.inf, None, 0
    for _ in range(max_epochs):
        ae.train()
        for b in _batches(len(Xt), batch, rng):
            opt.zero_grad()
            loss = ((ae(Xt[b]) - Xt[b]) ** 2).mean()
            loss.backward()
            opt.step()
        ae.eval()
        with torch.no_grad():
            v = float(((ae(Xv) - Xv) ** 2).mean())
        if v < best - 1e-9:
            best, best_state, wait = v, copy.deepcopy(ae.state_dict()), 0
        else:
            wait += 1
            if wait >= patience:
                break
    ae.load_state_dict(best_state)
    return ae, best


def build(name, n_in, Xtr=None, Xval=None, seed=0):
    if name in AE_VARIANTS:
        latent, freeze = AE_VARIANTS[name]
        ae, _ = fit_autoencoder(Xtr, Xval, latent=latent, seed=seed)
        return AEClassifier(ae, latent=latent, freeze=freeze)
    return MODELS[name](n_in)


def run_kfold(X, y, groups, name, n_folds=5, n_inits=3, seed=0, test_split=None,
              max_epochs=300, patience=25, verbose=False):
    """Treina `name` em k folds. Devolve dict com métricas por fold e scores do teste por fold."""
    dev, test = test_split if test_split is not None else split_test(y, groups, seed)
    Xd, yd, gd = X[dev], y[dev], groups[dev]
    skf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    cfg = TRAIN_CFG[name]
    folds = []
    for k, (tr, va) in enumerate(skf.split(np.zeros(len(yd)), yd, gd)):
        best = None
        for init in range(n_inits):
            s = seed * 1000 + k * 10 + init
            model = build(name, X.shape[1], Xd[tr], Xd[va], seed=s)
            model, sp, hist = fit_classifier(model, Xd[tr], yd[tr], Xd[va], yd[va], seed=s,
                                             max_epochs=max_epochs, patience=patience, **cfg)
            if best is None or sp > best[1]:
                best = (model, sp, hist)
        model, sp, hist = best
        s_val, s_test = predict(model, Xd[va]), predict(model, X[test])
        val_tab, thr = metrics.operating_point_table(s_val, yd[va])
        test_tab, _ = metrics.operating_point_table(s_test, y[test], thr)
        folds.append({"fold": k, "sp_val_max": sp, "sp_test_max": metrics.max_sp(s_test, y[test]),
                      "epochs": len(hist), "val": val_tab,
                      "test": test_tab, "thresholds": thr, "test_score": s_test, "model": model})
        if verbose:
            print(f"[{name}] fold {k}: SP_val={sp:.4f}  épocas={len(hist)}")
    return {"name": name, "folds": folds, "dev_idx": dev, "test_idx": test}


def summarize(result, split="val"):
    """Média ± desvio entre folds de P_D, P_F e SP em cada ponto de operação."""
    out = {}
    for op in metrics.OPERATING_POINTS:
        for m in ("pd", "pf", "sp"):
            v = np.array([f[split][op][m] for f in result["folds"]])
            out[f"{op}_{m}"] = (float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0)
    v = np.array([f["sp_val_max" if split == "val" else "sp_test_max"] for f in result["folds"]])
    out["sp_max"] = (float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0)
    return out
