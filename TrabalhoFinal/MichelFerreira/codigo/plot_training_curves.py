"""Plot available training histories without retraining."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from cpe727.results import load_result

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "resultados"
OUT = RESULTS / "curvas_treinamento"
OUT.mkdir(exist_ok=True)
records = []

def old_history(name, pre=False):
    result = load_result(RESULTS / f"{name}_result.pkl")
    history = result.pretraining_history if pre else result.history
    return [{"epoch": s.iteration, "train_loss": s.train_loss,
             "validation_loss": s.validation_loss} for s in history.steps]

def main():
    panels = [
        ("XGBoost", "RMSE", [("original", old_history("xgboost"))]),
        ("CNN", "MSE", [("original", old_history("cnn"))]),
        ("LSTM", "MSE", [("original", old_history("lstm"))]),
        ("Autoencoder · reconstrução", "MSE", [("original", old_history("autoencoder", True))]),
        ("Transformer", "MSE", [(str(seed), json.loads(
            (RESULTS / "holdout_runs" / f"transformer_split_{seed}.json").read_text(encoding="utf-8")
        )["history"]) for seed in range(42, 47)]),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(14, 8), constrained_layout=True)
    for ax, (title, metric, runs) in zip(axes.flat, panels):
        for seed, history in runs:
            for step in history:
                records.append({"model": title, "run": seed, **step})
            x = [s["epoch"] + 1 for s in history]
            for key, color in (("train_loss", "#2463a6"), ("validation_loss", "#c05428")):
                y = [s[key] for s in history]
                if len(runs) > 1:
                    ax.plot(x, y, color=color, alpha=.22, linewidth=.9)
                else:
                    ax.plot(x, y, color=color, linewidth=1.8,
                            label="Treino" if key == "train_loss" else "Validação")
        if len(runs) > 1:
            for key, color, label in (("train_loss", "#2463a6", "Treino"),
                                      ("validation_loss", "#c05428", "Validação")):
                y = np.array([[s[key] for s in h] for _, h in runs])
                ax.plot(np.arange(1, y.shape[1]+1), y.mean(axis=0), color=color,
                        linewidth=2.2, label=label + " · média")
        ax.set_title(title + (" (5 divisões)" if len(runs)>1 else " (1 execução)"))
        ax.set_xlabel("Rodada" if metric == "RMSE" else "Época")
        ax.set_ylabel(metric)
        ax.set_yscale("log")
        ax.grid(alpha=.2)
        ax.legend(fontsize=8)
    axes.flat[-1].axis("off")
    axes.flat[-1].text(0, .9, "Notas\n\nEscala vertical logarítmica.\n\nA cabeça linear usa mínimos quadrados.\nO histórico da cabeça MLP não está\ndisponível nos modelos salvos.", va="top", fontsize=11)
    fig.savefig(OUT / "curvas_treinamento.png", dpi=200)
    fig.savefig(OUT / "curvas_treinamento.pdf")
    plt.close(fig)
    with (OUT / "historicos.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["model", "run", "epoch", "train_loss", "validation_loss"])
        writer.writeheader()
        writer.writerows(records)
    print(OUT)

if __name__ == "__main__":
    main()
