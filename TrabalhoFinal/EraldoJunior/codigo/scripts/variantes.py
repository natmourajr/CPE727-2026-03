#!/usr/bin/env python
"""Treina variantes fixas (sem grade) numa condição, no protocolo da fase 2 do grid search.

Usado na ablação (configs/revisao/ablacao.toml), no teste com poucos rótulos (rotulos.toml) e nas curvas de
aprendizado (curvas.toml). A condição (dados, seleção, divisão, teste) vem de configs/grid/<condição>.toml, a
mesma de run_experiments.py; o teste é conferido contra a rodada original.

  python scripts/variantes.py --cond configs/grid/mu0.toml --variants configs/revisao/ablacao.toml \\
      --out results/revisao/ablacao/mu0 --workers 36

Teste rápido: --subsample 0.2 --folds 2 --repeats 1 --inits 1 --max-epochs 10 --only v1 v2

Saídas em --out (formato do grid search): table.md/.csv, config.json, scores.npz (<variante>_fold<j>, j = r·k +
fold), final.json (por fold: inicialização escolhida, limiares, épocas; curvas, se houver), timing.json.
"""
from __future__ import annotations

import argparse
import json
import os
import time
import tomllib
from pathlib import Path

VARIANT_KEYS = {"kind", "label_frac"}


def load_variants(path):
    """Lê o .toml de variantes. Com `label_frac = [...]` no topo, cada variante vira uma por fração."""
    from tfdl import grid
    with open(path, "rb") as f:
        cfg = tomllib.load(f)
    out = {}
    for name, v in cfg["variants"].items():
        base = {**cfg["train"], **(grid.MLP_DEFAULTS if v["kind"] == "mlp" else {})}
        hp = {k: (tuple(x) if isinstance(x, list) else x)
              for k, x in {**base, **{k: x for k, x in v.items() if k not in VARIANT_KEYS}}.items()}
        for frac in cfg.get("label_frac", [None]):
            key = name if frac is None else f"{name}_l{round(100 * frac):03d}"
            out[key] = {"kind": v["kind"], "hp": hp, "model": name, "combo": "",
                        **({"label_frac": float(frac)} if frac is not None else {})}
    return cfg, out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cond", required=True, help="condição, ex.: configs/grid/mu0.toml")
    ap.add_argument("--variants", required=True, help="ex.: configs/revisao/ablacao.toml")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--only", nargs="+", help="só estas variantes")
    ap.add_argument("--folds", type=int)
    ap.add_argument("--repeats", type=int)
    ap.add_argument("--inits", type=int)
    ap.add_argument("--max-epochs", type=int)
    ap.add_argument("--subsample", type=float)
    a = ap.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    from tfdl import grid

    with open(a.cond, "rb") as f:
        cond_cfg = tomllib.load(f)
    vcfg, variants = load_variants(a.variants)
    if a.only:
        variants = {k: v for k, v in variants.items() if k in a.only or v["model"] in a.only}
    p = dict(vcfg["protocol"])
    for k in ("folds", "repeats", "inits", "max_epochs"):
        if getattr(a, k) is not None:
            p[k] = getattr(a, k)
    ae_cfg = dict(vcfg["ae_pretrain"])
    if a.max_epochs:
        ae_cfg["max_epochs"] = min(ae_cfg["max_epochs"], a.max_epochs)
        p["patience"] = min(p["patience"], a.max_epochs)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    env = grid.environment(a.workers)
    print(json.dumps(env, ensure_ascii=False), flush=True)

    t0 = time.time()
    cond = grid.load_condition(cond_cfg["data"])
    print(f"{Path(a.cond).stem}: {len(cond.y)} clusters, desenvolvimento {len(cond.dev)}, teste {len(cond.test)}",
          flush=True)
    if a.subsample:
        cond = grid.subsample_events(cond, a.subsample)
    elif cond_cfg.get("reference") and Path(cond_cfg["reference"], "scores.npz").exists():
        print(grid.check_reference(cond, cond_cfg["reference"]), flush=True)
    t_load = time.time() - t0

    t0 = time.time()
    curves = bool(p.get("curves", False))
    results = grid.run_variants(cond, variants, p, cond_cfg["data"]["seed"], ae_cfg=ae_cfg, workers=a.workers,
                                repeats=p["repeats"], inits=p["inits"], log=lambda s: print(s, flush=True),
                                curves=curves)
    t_train = time.time() - t0
    cfg = {"data": cond_cfg["data"], "config_path": a.cond,
           "protocol": {**p, "final_inits": p["inits"], "final_repeats": p["repeats"]}}
    grid.write_final(out, cond, results, cfg, {"rule": "variantes fixas, sem escolha"},
                     extra_config={"env": env, "variants_config": a.variants,
                                   "variants": {k: {**v, "hp": {h: list(x) if isinstance(x, tuple) else x
                                                                for h, x in v["hp"].items()}}
                                                for k, v in variants.items()}})
    (out / "timing.json").write_text(json.dumps({"env": env, "load_s": t_load, "train_s": t_train,
                                                 "protocol": p, "n_variants": len(variants)}, indent=2,
                                                ensure_ascii=False))
    print((out / "table.md").read_text(), flush=True)


if __name__ == "__main__":
    main()
