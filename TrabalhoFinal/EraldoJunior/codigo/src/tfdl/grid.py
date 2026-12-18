"""Grid search dos hiperparâmetros, só na validação.

Duas fases, nas mesmas condições, seleção, normalização, divisão desenvolvimento/teste e folds de
``scripts/run_experiments.py`` / ``train.run_kfold``:

1. **Grade.** Cada combinação de cada modelo é treinada nos k folds do conjunto de desenvolvimento, com
   1 inicialização, e guarda o SP máximo de validação (média ± desvio entre folds), as épocas e o tempo.
   As funções desta fase recebem **só** os arrays de desenvolvimento: o teste não chega a elas.
2. **Final.** A combinação escolhida (``choose``) é retreinada no protocolo de sempre (k folds, melhor de
   3 inicializações pelo SP de validação, limiares calibrados na validação) e só então avaliada no teste.

Os treinos rodam em processos (um por tarefa, ``torch.set_num_threads(1)``). Os processos recebem só o
conjunto de desenvolvimento; as notas de teste da fase 2 são calculadas no processo principal, depois da
escolha da inicialização.

Diferença em relação a ``run_kfold``: aqui o gerador do PyTorch é semeado com a semente da tarefa antes de
construir a rede (em ``run_kfold`` os pesos iniciais das MLPs vêm do estado em que o treino anterior deixou o
gerador). Assim cada treino é reprodutível isoladamente, em qualquer ordem e em paralelo. As sementes de
treino (``seed·1000 + 10·fold + init``) são as mesmas.

Extensões da revisão, todas desligadas por padrão:

- ``run_variants``: treina variantes fixas (sem grade) no protocolo da fase 2, com validação cruzada **repetida**
  (repetição r usa folds e sementes de ``seed + r``; r = 0 é o protocolo de sempre). Usada na ablação, nos testes
  com poucos rótulos e nas curvas de aprendizado; ``run_phase2`` passou a chamá-la.
- ``hp["standardize"]``: z-score fixo das entradas, com média e desvio do fold de treino (``Standardize``).
- ``label_frac``: só uma fração dos rótulos do fold de treino (o pré-treino do AE continua vendo o fold inteiro).
- ``curves``: perda e SP de treino e de validação em cada época.
"""
from __future__ import annotations

import csv
import io
import itertools
import json
import os
import platform
import socket
import subprocess
import sys
import time
import tomllib
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import StratifiedGroupKFold
from torch import nn

from . import data, metrics, train
from .models import AEClassifier, Classifier, mlp, predict

LABELS = {"baseline": "Baseline (MLP 5, Micael)", "deep": "DeepNN", "deep_reg": "DeepNN + Regul.",
          "ae": "AutoEncoder + Classificador", "baseline_bn": "Baseline + BatchNorm"}
MLP_DEFAULTS = {"dropout": 0.0, "batchnorm": False}
INDEPENDENT_TEST_OFFSET = np.int64(1) << 52      # = run_experiments.py: ids de evento do teste independente


# ----------------------------------------------------------------------------------------- configuração
def load_config(path) -> dict:
    """Lê a condição (.toml) e o arquivo de grades que ela aponta; confere as grades."""
    path = Path(path)
    with open(path, "rb") as f:
        cond = tomllib.load(f)
    with open(path.parent / cond["grids"], "rb") as f:
        grids = tomllib.load(f)
    cfg = {**grids, **cond, "name": path.stem, "config_path": str(path)}
    for name, m in cfg["models"].items():
        if m["kind"] not in ("mlp", "ae"):
            raise ValueError(f"{name}: kind desconhecido {m['kind']!r}")
        if combo_id(m["fixed"], m["grid"]) not in {combo_id(c, m["grid"]) for c in combos(m)}:
            raise ValueError(f"{name}: a configuração fixa {m['fixed']} não está na grade")
    return cfg


def combos(model_cfg) -> list[dict]:
    """Produto cartesiano da grade de um modelo, na ordem do .toml."""
    g = model_cfg["grid"]
    return [dict(zip(g, vals)) for vals in itertools.product(*g.values())]


def _fmt(v):
    if isinstance(v, (list, tuple)):
        return "-".join(str(x) for x in v)
    if isinstance(v, float):
        return f"{v:g}"
    return str(v)


def combo_id(combo, grid_keys) -> str:
    """Nome legível e estável de uma combinação (só as chaves da grade, na ordem da grade)."""
    return " ".join(f"{k}={_fmt(combo[k])}" for k in grid_keys)


def hyperparams(cfg, model, combo) -> dict:
    """Hiperparâmetros completos: [train] + padrões do tipo de modelo + pontos da grade."""
    kind = cfg["models"][model]["kind"]
    hp = {**cfg["train"], **(MLP_DEFAULTS if kind == "mlp" else {}), **combo}
    return {k: (tuple(v) if isinstance(v, list) else v) for k, v in hp.items()}


# ----------------------------------------------------------------------------------------- modelos
class Standardize(nn.Module):
    """z-score fixo por anel: (x − média) / desvio, com média e desvio do fold de treino; sem parâmetros treináveis.

    Controle da ablação: separa "entradas bem condicionadas" (LeCun et al., 1998, Efficient
    BackProp, §4.3) de "BatchNorm" (Ioffe e Szegedy, 2015), que normaliza as camadas internas a cada lote.
    """

    def __init__(self, mean, std):
        super().__init__()
        std = np.where(np.asarray(std) > 1e-12, std, 1.0)        # anel constante (ex.: zerado pelo corte 2σ)
        self.register_buffer("mean", torch.as_tensor(np.asarray(mean), dtype=torch.float32))
        self.register_buffer("std", torch.as_tensor(np.asarray(std), dtype=torch.float32))

    def forward(self, x):
        return (x - self.mean) / self.std


def _mlp_net(hp, n_in, Xtr=None):
    net = mlp([n_in, *hp["hidden"], 1], dropout=hp["dropout"], batchnorm=hp["batchnorm"])
    if hp.get("standardize"):
        if Xtr is None:                       # só para contar parâmetros (n_params_of): o z-score não tem nenhum
            return nn.Sequential(Standardize(np.zeros(n_in), np.ones(n_in)), net)
        return nn.Sequential(Standardize(Xtr.mean(0), Xtr.std(0)), net)
    return net


def init_weights(model, scheme):
    """Inicialização dos pesos das camadas lineares.

    "default" (padrão): não mexe em nada; fica a do PyTorch (Kaiming uniforme, a = √5), a de todas as rodadas até a
    análise exploratória. "xavier_uniform": a da tese (p. 80; Glorot e Bengio, 2010), com vieses em zero, como o padrão
    ``glorot_uniform`` do Keras de onde vem o protocolo; usada só na variante ``configs/revisao/protocolo_tese.toml``.
    Sorteia do gerador global já semeado por ``build_model``, então é reprodutível.
    """
    if scheme in (None, "default"):
        return model
    if scheme != "xavier_uniform":
        raise ValueError(f"inicialização desconhecida: {scheme}")
    for m in model.modules():
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            nn.init.zeros_(m.bias)
    return model


def build_model(kind, hp, n_in, Xtr=None, Xval=None, seed=0, ae_cfg=None):
    """Monta a rede de uma combinação. O gerador do PyTorch é semeado antes (ver docstring do módulo).

    ``hp["init"]`` (opcional; padrão "default", que não muda nada): esquema de inicialização (``init_weights``)."""
    torch.manual_seed(seed)
    if kind == "mlp":
        return init_weights(Classifier(_mlp_net(hp, n_in, Xtr)), hp.get("init", "default"))
    if kind == "ae":
        ae, _ = train.fit_autoencoder(Xtr, Xval, latent=hp["latent"], hidden=tuple(hp["encoder"]), seed=seed,
                                      **(ae_cfg or {}))
        return AEClassifier(ae, latent=hp["latent"], freeze=hp["freeze"], head=tuple(hp["head"]))
    raise ValueError(kind)


def count_params(model) -> tuple[int, int]:
    """(total, treináveis). No AE o total inclui o encoder congelado (custo de inferência)."""
    ps = list(model.parameters())
    return sum(p.numel() for p in ps), sum(p.numel() for p in ps if p.requires_grad)


def n_params_of(kind, hp, n_in=100) -> tuple[int, int]:
    """Nº de parâmetros sem treinar nada (o AE é montado sem pré-treino só para contar)."""
    if kind == "mlp":       # sem build_model, para não mexer no gerador global do PyTorch
        return count_params(Classifier(_mlp_net(hp, n_in)))
    from .models import AutoEncoder
    ae = AutoEncoder(n_in, hp["latent"], tuple(hp["encoder"]))
    return count_params(AEClassifier(ae, latent=hp["latent"], freeze=hp["freeze"], head=tuple(hp["head"])))


def label_subsample(ytr, frac, seed):
    """Índices de uma fração `frac` dos rótulos do fold de treino, estratificada por classe (≥ 1 por classe)."""
    rng = np.random.default_rng([seed, 727])
    idx = [rng.choice(ic, max(1, int(round(frac * len(ic)))), replace=False)
           for ic in (np.flatnonzero(ytr == c) for c in (0, 1))]
    return np.sort(np.concatenate(idx))


class CurveRecorder:
    """Perda (BCE com o pos_weight do treino) e SP máximo, de treino e de validação, ao fim de cada época.

    Tudo em modo de avaliação (dropout desligado, BatchNorm com as estatísticas acumuladas), para que treino e
    validação sejam medidos do mesmo jeito; não sorteia nada, então não muda o treino.
    """

    def __init__(self, Xtr, ytr, Xva, yva):
        self.sets = {"train": (torch.as_tensor(Xtr), ytr), "val": (torch.as_tensor(Xva), yva)}
        pw = torch.tensor((ytr == 0).sum() / max((ytr == 1).sum(), 1), dtype=torch.float32)
        self.loss = nn.BCEWithLogitsLoss(pos_weight=pw)
        self.curve = {f"{s}_{m}": [] for s in self.sets for m in ("loss", "sp")}

    @torch.no_grad()
    def __call__(self, epoch, model, sp_val):
        model.eval()
        for name, (X, y) in self.sets.items():
            logits = torch.cat([model(X[i:i + 8192]) for i in range(0, len(X), 8192)])
            self.curve[f"{name}_loss"].append(float(self.loss(logits, torch.as_tensor(y, dtype=torch.float32))))
            self.curve[f"{name}_sp"].append(metrics.max_sp(torch.sigmoid(logits).numpy(), y))


def train_one(kind, hp, Xtr, ytr, Xva, yva, seed, protocol, ae_cfg, label_frac=1.0, label_seed=0, curves=False):
    """Um treino: monta (e, no AE, pré-treina) e ajusta com parada no SP máximo da validação.

    label_frac < 1: o classificador vê só essa fração dos rótulos do fold de treino (``label_subsample``, a mesma
    para todas as inicializações do fold); o pré-treino do AE usa o fold inteiro, sem rótulos. O lote vira
    min(lote, nº de exemplos da classe menor), a regra da tese (p. 80).
    """
    t0 = time.perf_counter()
    model = build_model(kind, hp, Xtr.shape[1], Xtr, Xva, seed=seed, ae_cfg=ae_cfg)
    t_pre = time.perf_counter() - t0
    batch, extra = hp["batch"], {}
    if label_frac < 1.0:
        keep = label_subsample(ytr, label_frac, label_seed)
        Xtr, ytr = Xtr[keep], ytr[keep]
        batch = int(min(batch, np.bincount(ytr, minlength=2).min()))
        extra = {"n_labeled": int(len(ytr)), "batch_used": batch}
    rec = CurveRecorder(Xtr, ytr, Xva, yva) if curves else None
    model, sp, hist = train.fit_classifier(model, Xtr, ytr, Xva, yva, lr=hp["lr"], weight_decay=hp["weight_decay"],
                                           batch=batch, max_epochs=protocol["max_epochs"],
                                           patience=protocol["patience"], seed=seed,
                                           **({"on_epoch": rec} if rec else {}))
    out = {"sp_val": float(sp), "epochs": len(hist), "best_epoch": int(np.argmax(hist)) + 1,
           "seconds": time.perf_counter() - t0, "seconds_pretrain": t_pre, **extra}
    if rec:
        out["curve"] = rec.curve
    return model, out


def task_seed(seed, fold, init):
    return seed * 1000 + fold * 10 + init                  # = train.run_kfold


# ----------------------------------------------------------------------------------------- dados
@dataclass
class Condition:
    X: np.ndarray            # anéis normalizados (desenvolvimento + teste)
    y: np.ndarray
    groups: np.ndarray
    dev: np.ndarray          # índices do conjunto de desenvolvimento
    test: np.ndarray         # índices do teste
    ds: data.Dataset         # para as shower shapes, E_T e η do teste (scores.npz)
    meta: dict


def load_condition(dcfg) -> Condition:
    """Mesma leitura, seleção, normalização e divisão de scripts/run_experiments.py."""
    ds = data.select(data.load_signal_background(dcfg["sig"], dcfg["bkg"], rings=dcfg["rings"]), et_min=dcfg["et_min"])
    independent = bool(dcfg.get("test_sig"))
    if independent:
        te = data.select(data.load_signal_background(dcfg["test_sig"], dcfg["test_bkg"], rings=dcfg["rings"]),
                         et_min=dcfg["et_min"])
        te.group = te.group + INDEPENDENT_TEST_OFFSET
        n_dev = len(ds)
        ds = data.Dataset.concat([ds, te])
        split = (np.arange(n_dev), np.arange(n_dev, len(ds)))
    X, y, g = data.normalize_rings(ds.rings), ds.label, ds.group
    if not independent:
        split = train.split_test(y, g, seed=dcfg["seed"])
    meta = {"n_sig": int((y == 1).sum()), "n_bkg": int((y == 0).sum()), "n_test": int(len(split[1])),
            "mu_dev": float(ds.avgmu[split[0]].mean()), "mu_test": float(ds.avgmu[split[1]].mean())}
    return Condition(X, y, g, split[0], split[1], ds, meta)


def make_folds(y_dev, g_dev, n_folds, seed):
    """Os folds de train.run_kfold: StratifiedGroupKFold(k, shuffle, random_state=seed) no desenvolvimento."""
    skf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    return list(skf.split(np.zeros(len(y_dev)), y_dev, g_dev))


def subsample_events(cond: Condition, frac, seed=0) -> Condition:
    """Só para o teste rápido: mantém uma fração dos eventos, no desenvolvimento e no teste."""
    rng = np.random.default_rng(seed)
    ev = np.unique(cond.groups)
    keep = np.isin(cond.groups, rng.choice(ev, max(1, int(frac * len(ev))), replace=False))
    return Condition(cond.X, cond.y, cond.groups, cond.dev[keep[cond.dev]], cond.test[keep[cond.test]], cond.ds,
                     {**cond.meta, "subsample": frac})


def check_reference(cond: Condition, ref_dir) -> str:
    """Confere que o teste (índices e rótulos) é o mesmo da rodada original de run_experiments.py."""
    z = np.load(Path(ref_dir) / "scores.npz")
    if not (np.array_equal(z["test_idx"], cond.test) and np.array_equal(z["y_test"], cond.y[cond.test])):
        raise AssertionError(f"teste diferente do de {ref_dir}")
    return f"teste idêntico ao de {ref_dir} ({len(cond.test)} clusters)"


# ----------------------------------------------------------------------------------------- processos
_W = {}


def _worker_init(X_dev, y_dev, folds):
    torch.set_num_threads(1)
    _W.update(X=X_dev, y=y_dev, folds=folds)


def _run_tasks(fn, tasks, workers, init_args, on_result):
    """Roda fn(task) em `workers` processos (0 = no próprio processo, para testes)."""
    if workers == 0:
        _W_saved = dict(_W)
        _W.update(X=init_args[0], y=init_args[1], folds=init_args[2])
        try:
            for t in tasks:
                on_result(t, fn(t))
        finally:
            _W.clear(); _W.update(_W_saved)
        return
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn"), initializer=_worker_init,
                             initargs=init_args) as ex:
        futs = {ex.submit(fn, t): t for t in tasks}
        for fut in as_completed(futs):
            on_result(futs[fut], fut.result())


def _fold_arrays(k):
    tr, va = _W["folds"][k]
    X, y = _W["X"], _W["y"]
    return X[tr], y[tr], X[va], y[va]


def _phase1_task(t):
    Xtr, ytr, Xva, yva = _fold_arrays(t["fold"])
    _, rec = train_one(t["kind"], t["hp"], Xtr, ytr, Xva, yva, t["seed"], t["protocol"], t["ae_cfg"])
    return rec


def _phase2_task(t):
    """Devolve a rede serializada em bytes: um nn.Module devolvido direto viaja por descritores de arquivo
    (torch.multiprocessing) e, com ~90 redes guardadas, estoura o limite de 1024 descritores do processo."""
    Xtr, ytr, Xva, yva = _fold_arrays(t["fold"])
    model, rec = train_one(t["kind"], t["hp"], Xtr, ytr, Xva, yva, t["seed"], t["protocol"], t["ae_cfg"],
                           label_frac=t.get("label_frac", 1.0), label_seed=t.get("label_seed", 0),
                           curves=t.get("curves", False))
    buf = io.BytesIO()
    torch.save(model, buf)
    return buf.getvalue(), rec


def _load_model(blob):
    return torch.load(io.BytesIO(blob), weights_only=False)


def _cost_rank(t):
    """Tarefas caras primeiro (AE, lote pequeno, rede larga), para equilibrar os processos."""
    hp = t["hp"]
    width = sum(hp.get("hidden", ())) + sum(hp.get("encoder", ())) * 2
    return -((t["kind"] == "ae") * 1e6 + width * 1024 / hp["batch"])


# ----------------------------------------------------------------------------------------- fase 1
def phase1_tasks(cfg, models=None, folds=None, limit_combos=None):
    p = cfg["protocol"]
    protocol = {"max_epochs": p["max_epochs"], "patience": p["patience"]}
    ae_cfg = dict(cfg["ae_pretrain"])
    seed = cfg["data"]["seed"]
    tasks = []
    for name in models or cfg["models"]:
        m = cfg["models"][name]
        cs = combos(m)
        if limit_combos:
            fixed_id = combo_id(m["fixed"], m["grid"])
            cs = [c for c in cs if combo_id(c, m["grid"]) == fixed_id] + \
                 [c for c in cs if combo_id(c, m["grid"]) != fixed_id][:limit_combos - 1]
        for c in cs:
            for k in folds if folds is not None else range(p["folds"]):
                for init in range(p["grid_inits"]):
                    tasks.append({"model": name, "kind": m["kind"], "combo": combo_id(c, m["grid"]),
                                  "hp": hyperparams(cfg, name, c), "fold": k, "init": init,
                                  "seed": task_seed(seed, k, init), "protocol": protocol, "ae_cfg": ae_cfg})
    return sorted(tasks, key=_cost_rank)


def _task_key(t):
    return f"{t['model']}|{t['combo']}|{t['fold']}|{t['init']}|{t['protocol']['max_epochs']}"


def run_phase1(X_dev, y_dev, g_dev, cfg, workers=0, models=None, only_folds=None, limit_combos=None,
               progress=None, log=print):
    """Fase 1. Recebe SÓ o conjunto de desenvolvimento. Devolve a lista de treinos (um por tarefa).

    progress: arquivo .jsonl; treinos já gravados nele são reaproveitados (retomada após queda).
    """
    folds = make_folds(y_dev, g_dev, cfg["protocol"]["folds"], cfg["data"]["seed"])
    tasks = phase1_tasks(cfg, models, only_folds, limit_combos)
    done = {}
    if progress and Path(progress).exists():
        for line in Path(progress).read_text().splitlines():
            r = json.loads(line)
            done[r["key"]] = r
    todo = [t for t in tasks if _task_key(t) not in done]
    log(f"fase 1: {len(tasks)} treinos ({len(tasks) - len(todo)} já feitos), {workers} processos")
    runs = [done[_task_key(t)] for t in tasks if _task_key(t) in done]
    t0, n = time.time(), len(runs)

    def on_result(t, rec):
        nonlocal n
        r = {"key": _task_key(t), "model": t["model"], "combo": t["combo"], "fold": t["fold"], "init": t["init"],
             "seed": t["seed"], "max_epochs": t["protocol"]["max_epochs"], **rec}
        runs.append(r)
        n += 1
        if progress:
            with open(progress, "a") as f:
                f.write(json.dumps(r) + "\n")
        log(f"[{n}/{len(tasks)} {time.time() - t0:.0f} s] {t['model']} {t['combo']} fold {t['fold']}: "
            f"SP_val={rec['sp_val']:.4f} épocas={rec['epochs']} {rec['seconds']:.0f} s")

    _run_tasks(_phase1_task, todo, workers, (X_dev, y_dev, folds), on_result)
    return runs


def run_phase1_condition(cond: Condition, cfg, **kw):
    """Fase 1 de uma condição: só as linhas de desenvolvimento seguem; o teste fica para trás."""
    dev = cond.dev
    return run_phase1(cond.X[dev], cond.y[dev], cond.groups[dev], cfg, **kw)


def summarize_grid(runs, cfg, n_in=100):
    """Uma linha por (modelo, combinação): SP de validação (média ± desvio entre folds), épocas e tempo."""
    rows = []
    for name, m in cfg["models"].items():
        fixed_id = combo_id(m["fixed"], m["grid"])
        for c in combos(m):
            cid = combo_id(c, m["grid"])
            rs = sorted((r for r in runs if r["model"] == name and r["combo"] == cid), key=lambda r: r["fold"])
            if not rs:
                continue
            sp = np.array([r["sp_val"] for r in rs])
            hp = hyperparams(cfg, name, c)
            n_tot, n_tr = n_params_of(m["kind"], hp, n_in)
            rows.append({"model": name, "combo": cid, "is_fixed": cid == fixed_id, "n_params": n_tot,
                         "n_trainable": n_tr, "n_folds": len(rs), "sp_val_mean": float(sp.mean()),
                         "sp_val_sd": float(sp.std(ddof=1)) if len(sp) > 1 else 0.0,
                         "sp_val_folds": " ".join(f"{v:.5f}" for v in sp),
                         "epochs_mean": float(np.mean([r["epochs"] for r in rs])),
                         "best_epoch_mean": float(np.mean([r["best_epoch"] for r in rs])),
                         "seconds_mean": float(np.mean([r["seconds"] for r in rs])),
                         "seconds_total": float(np.sum([r["seconds"] for r in rs])),
                         "hp": {k: (list(v) if isinstance(v, tuple) else v) for k, v in hp.items()}})
    return rows


def choose(rows, tie_se=1.0):
    """Regra do "um erro-padrão" (ESL §7.10). Devolve (escolha da regra, escolha de maior média, detalhes).

    EP = desvio-padrão entre folds / √k da combinação de maior média. Empatam com ela as combinações com média ≥
    média_melhor − tie_se·EP; entre essas vence a de menos parâmetros (total) e, persistindo, a de maior média.
    """
    top = max(rows, key=lambda r: r["sp_val_mean"])
    se = top["sp_val_sd"] / np.sqrt(top["n_folds"])
    thr = top["sp_val_mean"] - tie_se * se
    tied = [r for r in rows if r["sp_val_mean"] >= thr]
    rule = min(tied, key=lambda r: (r["n_params"], -r["sp_val_mean"]))
    return rule, top, {"top_se": float(se), "threshold": float(thr), "tied": [r["combo"] for r in tied]}


RULE = ("regra do um erro-padrão (ESL §7.10): parte da combinação de maior SP máximo médio de validação; as com média ≥ "
        "média_melhor − {tie_se}·EP_melhor (EP = desvio entre folds / √k) contam como empate e, entre elas, vence a de "
        "menos parâmetros (total); persistindo, a de maior média")


def select_best(grid_rows, cfg):
    """Por modelo: a escolha da regra (chaves sem prefixo, a "escolhida") e a de maior média (prefixo top_)."""
    tie_se = cfg["protocol"]["tie_se"]
    out = {"rule": RULE.format(tie_se=tie_se), "tie_se": tie_se, "models": {}}
    for name in cfg["models"]:
        rows = [r for r in grid_rows if r["model"] == name]
        if not rows:
            continue
        rule, top, info = choose(rows, tie_se)
        fixed = next((r for r in rows if r["is_fixed"]), None)
        out["models"][name] = {
            "combo": rule["combo"], "hp": rule["hp"], "n_params": rule["n_params"],
            "sp_val_mean": rule["sp_val_mean"], "sp_val_sd": rule["sp_val_sd"], "is_fixed": rule["is_fixed"],
            "top_combo": top["combo"], "top_hp": top["hp"], "top_n_params": top["n_params"],
            "top_sp_val": top["sp_val_mean"], "top_sd": top["sp_val_sd"], "top_is_fixed": top["is_fixed"],
            "same": rule["combo"] == top["combo"], **info,
            "fixed_combo": fixed and fixed["combo"], "fixed_sp_val_mean": fixed and fixed["sp_val_mean"],
            "fixed_sp_val_sd": fixed and fixed["sp_val_sd"]}
    return out


def final_variants(best, models=None):
    """Treinos da fase 2: {chave: (modelo, combinação, hp)}. A chave do modelo é a escolha da regra (é ela que vai
    para scores.npz como <modelo>_fold<k>); <modelo>_top é a de maior média, só quando difere."""
    out = {}
    for n, b in best["models"].items():
        if models and n not in models:
            continue
        out[n] = (n, b["combo"], b["hp"])
        if not b["same"]:
            out[n + "_top"] = (n, b["top_combo"], b["top_hp"])
    return out


def label(key):
    if key in LABELS:
        return LABELS[key]
    base = key.removesuffix("_top")
    return f"{LABELS.get(base, base)} (maior média)" if key.endswith("_top") else key


GRID_FIELDS = ["model", "combo", "is_fixed", "n_params", "n_trainable", "n_folds", "sp_val_mean", "sp_val_sd",
               "sp_val_folds", "epochs_mean", "best_epoch_mean", "seconds_mean", "seconds_total"]


def write_grid(out, grid_rows, best):
    out = Path(out)
    with open(out / "grid.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=GRID_FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(grid_rows)
    md = ["| Modelo | Combinação | Parâmetros | SP máx val (%) | Épocas | Tempo médio (s) | |",
          "|---|---|---|---|---|---|---|"]
    for r in grid_rows:
        b = best["models"].get(r["model"], {})
        mark = " ".join(x for x, ok in (("**regra 1 EP**", r["combo"] == b.get("combo")),
                                          ("maior média", r["combo"] == b.get("top_combo")),
                                          ("atual", r["is_fixed"])) if ok)
        md.append(f"| {LABELS[r['model']]} | {r['combo']} | {r['n_params']} | {100 * r['sp_val_mean']:.2f} ± "
                  f"{100 * r['sp_val_sd']:.2f} | {r['epochs_mean']:.0f} | {r['seconds_mean']:.0f} | {mark} |")
    (out / "grid.md").write_text("\n".join(md) + "\n")
    (out / "best.json").write_text(json.dumps(best, indent=2, ensure_ascii=False))


# ----------------------------------------------------------------------------------------- fase 2
def run_phase2(cond: Condition, best, cfg, workers=0, models=None, log=print):
    """Fase 2: retreina as escolhas (k folds × final_inits) e só então avalia no teste.

    Treina a escolha da regra de cada modelo e, quando difere, também a de maior média (``final_variants``), com as
    mesmas sementes. ``protocol.final_repeats`` (padrão 1) repete a validação cruzada com outros folds
    (``run_variants``).

    Igual a train.run_kfold: em cada fold fica a inicialização de maior SP de validação (a primeira, em
    empate); limiares calibrados na validação para P_D = 90/95/99 % e aplicados no teste.
    """
    variants = {key: {"kind": cfg["models"][base]["kind"], "hp": hp, "model": base, "combo": combo}
                for key, (base, combo, hp) in final_variants(best, models).items()}
    p = cfg["protocol"]
    return run_variants(cond, variants, p, cfg["data"]["seed"], ae_cfg=dict(cfg["ae_pretrain"]), workers=workers,
                        repeats=p.get("final_repeats", 1), inits=p["final_inits"], log=log)


def run_variants(cond: Condition, variants, protocol, seed, ae_cfg=None, workers=0, repeats=1, inits=3, log=print,
                 curves=False):
    """Treina variantes fixas no protocolo da fase 2, com validação cruzada repetida, e avalia no teste.

    variants: {chave: {"kind", "hp", opcionais "label_frac", "model", "combo"}}. Repetição r: folds e sementes de
    ``seed + r`` (r = 0 é o protocolo de sempre). Os modelos da repetição r ficam nos índices
    ``r·k + fold`` (``folds[j]["fold"]``), com ``repeat`` e ``fold_in_repeat`` ao lado.
    Os rótulos de ``label_frac`` dependem só de (repetição, fold): as inicializações e as variantes de um mesmo
    fold veem o mesmo subconjunto.
    """
    k = protocol["folds"]
    X_dev, y_dev, g_dev = cond.X[cond.dev], cond.y[cond.dev], cond.groups[cond.dev]
    all_folds = [f for r in range(repeats) for f in make_folds(y_dev, g_dev, k, seed + r)]
    prot = {"max_epochs": protocol["max_epochs"], "patience": protocol["patience"]}
    tasks = []
    for key, v in variants.items():
        hp = {h: (tuple(x) if isinstance(x, list) else x) for h, x in v["hp"].items()}
        for r in range(repeats):
            for f in range(k):
                for i in range(inits):
                    tasks.append({"model": key, "kind": v["kind"], "hp": hp, "fold": r * k + f, "init": i,
                                  "seed": task_seed(seed + r, f, i), "protocol": prot, "ae_cfg": dict(ae_cfg or {}),
                                  "label_frac": v.get("label_frac", 1.0), "label_seed": task_seed(seed + r, f, 0),
                                  "curves": curves})
    trained = {}
    t0 = time.time()

    def on_result(t, res):
        trained[(t["model"], t["fold"], t["init"])] = res
        log(f"[fase 2 {len(trained)}/{len(tasks)} {time.time() - t0:.0f} s] {t['model']} fold {t['fold']} "
            f"init {t['init']}: SP_val={res[1]['sp_val']:.4f} épocas={res[1]['epochs']}")

    _run_tasks(_phase2_task, sorted(tasks, key=_cost_rank), workers, (X_dev, y_dev, all_folds), on_result)

    X_te, y_te = cond.X[cond.test], cond.y[cond.test]
    results = {}
    for n, v in variants.items():
        fold_rows = []
        for j, (_, va) in enumerate(all_folds):
            best_i = None
            for i in range(inits):                     # 1ª de maior SP, como em run_kfold
                if best_i is None or trained[(n, j, i)][1]["sp_val"] > trained[(n, j, best_i)][1]["sp_val"]:
                    best_i = i
            blob, rec = trained[(n, j, best_i)]
            model = _load_model(blob)
            s_val, s_test = predict(model, X_dev[va]), predict(model, X_te)   # teste só aqui
            val_tab, thr = metrics.operating_point_table(s_val, y_dev[va])
            test_tab, _ = metrics.operating_point_table(s_test, y_te, thr)
            row = {"fold": j, "init": best_i, "sp_val_max": rec["sp_val"],
                   "sp_test_max": metrics.max_sp(s_test, y_te), "epochs": rec["epochs"],
                   "val": val_tab, "test": test_tab, "thresholds": thr, "test_score": s_test,
                   "inits": [trained[(n, j, i)][1] for i in range(inits)]}
            if repeats > 1:
                row.update(repeat=j // k, fold_in_repeat=j % k)
            fold_rows.append(row)
        results[n] = {"name": n, "model": v.get("model", n), "combo": v.get("combo", ""), "folds": fold_rows,
                      "dev_idx": cond.dev, "test_idx": cond.test, "repeats": repeats,
                      "label_frac": v.get("label_frac", 1.0)}
    return results


def _fmt_pct(m, s):
    return f"{m * 100:.2f} ± {s * 100:.2f}"


def write_final(out, cond: Condition, results, cfg, best, extra_config=None):
    """Os arquivos de run_experiments.py (table.md/.csv, config.json, scores.npz) + final.json."""
    out = Path(out)
    rows, md = [], ["| Modelo | Conjunto | SP máx | Tight P_D / P_F | Medium P_D / P_F | Loose P_D / P_F |",
                    "|---|---|---|---|---|---|"]
    for name, res in results.items():
        for split_name in ("val", "test"):
            s = train.summarize(res, split_name)
            rows.append({"model": name, "split": split_name, **{k: f"{v[0]:.5f}±{v[1]:.5f}" for k, v in s.items()}})
            cells = [f"{_fmt_pct(*s[op + '_pd'])} / {_fmt_pct(*s[op + '_pf'])}" for op in metrics.OPERATING_POINTS]
            md.append(f"| {label(name)} | {split_name} | {_fmt_pct(*s['sp_max'])} | " + " | ".join(cells) + " |")
    with open(out / "table.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    (out / "table.md").write_text("\n".join(md) + "\n")
    d, p = cfg["data"], cfg["protocol"]
    conf = {"sig": d["sig"], "bkg": d["bkg"], "test_sig": d.get("test_sig") or None,
            "test_bkg": d.get("test_bkg") or None, "rings": d["rings"], "out": str(out),
            "models": list(results), "folds": p["folds"], "repeats": p.get("final_repeats", 1),
            "inits": p["final_inits"], "max_epochs": p["max_epochs"],
            "patience": p["patience"], "et_min": d["et_min"], "seed": d["seed"], **cond.meta,
            "grid_config": cfg["config_path"], "chosen": {n: r["combo"] for n, r in results.items()}, "rule": best["rule"],
            **(extra_config or {})}
    (out / "config.json").write_text(json.dumps(conf, indent=2, ensure_ascii=False))
    te = cond.test
    np.savez_compressed(out / "scores.npz", test_idx=te, y_test=cond.y[te],
                        **{f"{n}_fold{f['fold']}": f["test_score"] for n, r in results.items() for f in r["folds"]},
                        **{f"ss_{v}": cond.ds.ss[v][te] for v in data.SHOWER_SHAPES},
                        et_test=cond.ds.et[te], eta_test=cond.ds.eta[te])
    final = {n: [{k: v for k, v in f.items() if k not in ("test_score",)} for f in r["folds"]]
             for n, r in results.items()}
    (out / "final.json").write_text(json.dumps(final, indent=2, ensure_ascii=False, default=float))


# ----------------------------------------------------------------------------------------- ambiente
def environment(workers) -> dict:
    cpu = "?"
    try:
        cpu = next(line.split(":", 1)[1].strip() for line in open("/proc/cpuinfo") if line.startswith("model name"))
    except (OSError, StopIteration):
        pass
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                                check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        commit = os.environ.get("GRID_COMMIT", "?")
    import sklearn
    return {"host": socket.gethostname(), "cpu": cpu, "cpus": os.cpu_count(), "workers": workers,
            "nice": os.nice(0), "python": platform.python_version(), "torch": torch.__version__,
            "numpy": np.__version__, "sklearn": sklearn.__version__, "commit": commit, "argv": sys.argv}
