#!/usr/bin/env python
"""Custo de inferência de cada modelo (revisão, item 6).

Por quê: o NeuralRinger roda na FastCalo, a etapa rápida do HLT, com orçamento de latência (tese p. 32 e 36: o HLT
tem latência média da ordem de centenas de ms por evento, e a etapa rápida existe para rejeitar cedo e barato).
A tese escolhe a topologia "com menor complexidade possível" (p. 80). Um modelo 45× maior precisa mostrar quanto
custa. Mede-se, por RoI (um cluster):

- parâmetros e multiplicações-acumulações (MACs) de uma inferência; o BatchNorm é dobrado na camada linear
  anterior para a inferência (custo zero), o que é exato em modo de avaliação;
- latência numa CPU, 1 thread: (a) PyTorch, lote de 1 (inclui o custo fixo de chamada do framework); (b) NumPy com
  BN dobrado, lote de 1 (próximo de uma implementação enxuta, como a do trigger); (c) PyTorch, lote de 1024
  (custo por RoI quando há muitas por evento). Mediana de N repetições após aquecimento.

  python scripts/custo_inferencia.py --out results/revisao/analise/custo
Os pesos são aleatórios: a latência não depende dos valores (só da arquitetura).
"""
from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from tfdl import grid
from tfdl.models import AEClassifier, AutoEncoder

ARCH = {   # nome: (kind, hp) — os do artigo; as escolhas da rodada 2 entram por --grid-root
    "Baseline (100-5-1)": ("mlp", {"hidden": (5,), "dropout": 0.0, "batchnorm": False}),
    "Baseline + BN": ("mlp", {"hidden": (5,), "dropout": 0.0, "batchnorm": True}),
    "DeepNN (128-64-32)": ("mlp", {"hidden": (128, 64, 32), "dropout": 0.0, "batchnorm": False}),
    "DeepNN + Regul. (128-64-32, BN)": ("mlp", {"hidden": (128, 64, 32), "dropout": 0.3, "batchnorm": True}),
    "AE + Classif. (64-32-8 + 16)": ("ae", {"encoder": (64, 32), "latent": 8, "head": (16,), "freeze": True}),
}


def build(kind, hp, n_in=100):
    torch.manual_seed(0)
    if kind == "mlp":
        return grid.Classifier(grid._mlp_net(hp, n_in)).eval()
    ae = AutoEncoder(n_in, hp["latent"], tuple(hp["encoder"]))
    return AEClassifier(ae, latent=hp["latent"], freeze=True, head=tuple(hp["head"])).eval()


def fold_linear_layers(model):
    """Lista (W, b, relu_depois) com o BatchNorm dobrado na linear anterior (modo de avaliação)."""
    mods = [m for m in model.modules() if isinstance(m, (nn.Linear, nn.BatchNorm1d, nn.ReLU))]
    layers = []
    for m in mods:
        if isinstance(m, nn.Linear):
            layers.append([m.weight.detach().numpy().astype(np.float32).copy(),
                           m.bias.detach().numpy().astype(np.float32).copy(), False])
        elif isinstance(m, nn.BatchNorm1d):
            W, b, _ = layers[-1]
            g = (m.weight / torch.sqrt(m.running_var + m.eps)).detach().numpy()
            layers[-1][0] = (W * g[:, None]).astype(np.float32)
            layers[-1][1] = ((b - m.running_mean.numpy()) * g + m.bias.detach().numpy()).astype(np.float32)
        else:
            layers[-1][2] = True
    return layers


def numpy_forward(layers, x):
    for W, b, relu in layers:
        x = W @ x + b
        if relu:
            x = np.maximum(x, 0)
    return x


def timeit(fn, n):
    for _ in range(max(50, n // 10)):
        fn()
    ts = np.empty(n)
    for i in range(n):
        t = time.perf_counter_ns()
        fn()
        ts[i] = time.perf_counter_ns() - t
    return float(np.median(ts)) / 1e3        # µs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="results/revisao/analise/custo")
    ap.add_argument("--grid-root", default="results/grid_r2", help="acrescenta as escolhas (regra) da rodada 2")
    ap.add_argument("--n", type=int, default=5000)
    a = ap.parse_args()
    torch.set_num_threads(1)
    arch = dict(ARCH)
    gr = Path(a.grid_root)
    for cond in ("mu0", "mu0_l0", "mu250_300", "mu250_300_l0"):
        f = gr / cond / "best.json"
        if f.exists():
            for m, b in json.loads(f.read_text())["models"].items():
                kind = "ae" if m == "ae" else "mlp"
                hp = {k: tuple(v) if isinstance(v, list) else v for k, v in b["hp"].items()}
                if kind == "mlp":
                    hp = {"hidden": hp["hidden"], "dropout": hp.get("dropout", 0.0), "batchnorm": hp.get("batchnorm",
                                                                                                        False)}
                if kind == "mlp":
                    desc = "100-" + "-".join(map(str, hp["hidden"])) + "-1" + (", BN" if hp["batchnorm"] else "")
                else:
                    desc = (f"encoder {'-'.join(map(str, hp['encoder']))}-{hp['latent']} + "
                            f"{'-'.join(map(str, hp['head']))}-1")
                if not any(v == (kind, hp) for v in arch.values()):    # só a arquitetura importa para o custo
                    arch[f"rodada 2, {m} ({desc})"] = (kind, hp)
    x1 = np.random.default_rng(0).random(100, dtype=np.float32)
    xb = torch.as_tensor(np.random.default_rng(1).random((1024, 100), dtype=np.float32))
    rows = []
    for nm, (kind, hp) in arch.items():
        model = build(kind, hp)
        layers = fold_linear_layers(model)
        macs = int(sum(W.size for W, _, _ in layers))
        n_par = sum(p.numel() for p in model.parameters())
        with torch.no_grad():
            ref = model(torch.as_tensor(x1)[None]).numpy()[0]
            assert np.allclose(numpy_forward(layers, x1)[0], ref, atol=1e-4), nm   # BN dobrado = modelo
            t1 = timeit(lambda: model(torch.as_tensor(x1)[None]), a.n)
            tb = timeit(lambda: model(xb), max(200, a.n // 20)) / 1024
        tn = timeit(lambda: numpy_forward(layers, x1), a.n)
        rows.append({"modelo": nm, "parametros": n_par, "macs": macs, "torch_lote1_us": t1, "numpy_lote1_us": tn,
                     "torch_lote1024_us_por_roi": tb})
        print(rows[-1], flush=True)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cpu = next((l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")), "?")
    env = {"host": platform.node(), "cpu": cpu, "threads": 1, "torch": torch.__version__, "numpy": np.__version__,
           "n": a.n}
    base = rows[0]
    md = ["# Custo de inferência por RoI (revisão, item 6)", "",
          f"CPU: {cpu}, 1 thread; torch {torch.__version__}, NumPy {np.__version__}; mediana de {a.n} chamadas. "
          "MACs = multiplicações-acumulações por inferência (BN dobrado na linear, custo zero). A latência com "
          "lote 1 em PyTorch é dominada pelo custo fixo de chamada; a de NumPy com BN dobrado mede melhor a conta "
          "em si.", "",
          "| Modelo | Parâmetros | MACs | × baseline | PyTorch, lote 1 (µs) | NumPy, lote 1 (µs) | "
          "PyTorch, lote 1024 (µs por RoI) |", "|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['modelo']} | {r['parametros']} | {r['macs']} | {r['macs'] / base['macs']:.0f}× | "
                  f"{r['torch_lote1_us']:.1f} | {r['numpy_lote1_us']:.1f} | {r['torch_lote1024_us_por_roi']:.2f} |")
    (out / "custo.md").write_text("\n".join(md) + "\n")
    (out / "custo.json").write_text(json.dumps({"env": env, "rows": rows}, indent=2, ensure_ascii=False))
    print("\n".join(md))


if __name__ == "__main__":
    main()
