"""
Tables and figures of the paper from the evaluated models.

    python analysis.py                      writes to resultados/{figuras,tabelas}
    python analysis.py --out /tmp/figs --width 4.8

Figures of merit are mean +- std over the 5 folds, each fold with its best initialisation and
evaluated on its own validation events. Plots use the best model over folds and
initialisations (highest validation SP).
"""

import argparse
import itertools
import json
import locale
import os
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import mplhep
import numpy as np
import pandas as pd
from scipy.stats import binomtest, wilcoxon
from sklearn.metrics import roc_curve

from common import MODELS, load_config, load_inputs

try:
    locale.setlocale(locale.LC_NUMERIC, "pt_BR.UTF-8")
except locale.Error:
    pass

LABELS = {"mlp_rings": "MLP (anéis)", "mlp": "MLP", "kan": "KAN", "cnn1d": "CNN1D", "ftt": "FT-Transformer"}
COLORS = {"mlp_rings": "#257de0", "mlp": "#f47230", "kan": "#00b894", "cnn1d": "#f2a600", "ftt": "#ee7fac"}
MARKERS = {"mlp_rings": "o", "mlp": "s", "kan": "^", "cnn1d": "D", "ftt": "v"}
LINESTYLES = {"mlp_rings": (0, (1, 1.5)), "mlp": "-", "kan": "--", "cnn1d": "-.", "ftt": (0, (5, 1, 1, 1, 1, 1))}
SIGNAL_COLOR, BACKGROUND_COLOR = "tab:blue", "tab:orange"
INK, INK_2 = "#191919", "#666666"

REGIONS = {"barrel": "Barril", "crack": "Crack"}
REGION_LONG = {"barrel": r"barril, $|\eta|<0{,}8$", "crack": r"crack, $1{,}37\leq|\eta|<1{,}54$"}
OPS = ["tight", "medium", "loose", "very_loose"]
OP_LABELS = {"tight": "Tight", "medium": "Medium", "loose": "Loose", "very_loose": "Very Loose"}
LAYERS = [("PS", 8), ("EM1", 64), ("EM2", 8), ("EM3", 8), ("HAD", 12)]

# Student t, two-sided 5%, by degrees of freedom.
T_CRIT = {4: 2.776, 3: 3.182, 2: 4.303}

plt.style.use(mplhep.style.ATLAS)
plt.rcParams.update({
    "font.size": 8.5, "axes.labelsize": 8.5, "axes.titlesize": 9, "legend.fontsize": 7.5,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "axes.labelpad": 3, "lines.linewidth": 1.4,
    "lines.markersize": 4.5, "axes.linewidth": 0.7,
    "xtick.major.size": 4, "xtick.minor.size": 2, "ytick.major.size": 4, "ytick.minor.size": 2,
    "xtick.major.width": 0.6, "xtick.minor.width": 0.5, "ytick.major.width": 0.6, "ytick.minor.width": 0.5,
    "legend.borderpad": 0.4, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    "axes.formatter.use_locale": True, "axes.autolimit_mode": "data",
})


class Analysis:

    def __init__(self, cfg: Dict, out: str, width: float, height_scale: float) -> None:
        self.cfg = cfg
        self.fig_dir = os.path.join(out, "figuras")
        self.tab_dir = os.path.join(out, "tabelas")
        self.width = width
        self.height_scale = height_scale
        os.makedirs(self.fig_dir, exist_ok=True)
        os.makedirs(self.tab_dir, exist_ok=True)
        self.long = self._load_long()

    # ------------------------------------------------------------------------------- inputs

    def run_dir(self, model: str, region: str) -> str:
        return os.path.join(self.cfg["results_dir"], model, region)

    def _load_long(self) -> pd.DataFrame:
        frames = []
        for model in MODELS:
            for region in REGIONS:
                df = pd.read_csv(os.path.join(self.run_dir(model, region), "folds_long.csv"))
                df["model"], df["region"] = model, region
                frames.append(df)
        return pd.concat(frames, ignore_index=True)

    def best_record(self, model: str, region: str) -> Dict:
        with open(os.path.join(self.run_dir(model, region), "best_model.json")) as handle:
            return json.load(handle)

    def scores(self, model: str, region: str, fold: int) -> pd.DataFrame:
        """Validation events of one fold."""
        df = pd.read_parquet(os.path.join(self.run_dir(model, region), "scores", f"fold_{fold}.parquet"))
        return df[~df["in_sample"]]

    def best_scores(self, model: str, region: str):
        rec = self.best_record(model, region)
        df = self.scores(model, region, rec["fold"])
        return df["y_true"].to_numpy(), df["y_score"].to_numpy(), rec

    def save(self, fig: plt.Figure, name: str) -> None:
        fig.savefig(os.path.join(self.fig_dir, name))
        plt.close(fig)

    def write(self, lines: List[str], name: str) -> None:
        with open(os.path.join(self.tab_dir, name), "w") as handle:
            handle.write("\n".join(lines) + "\n")

    # ------------------------------------------------------------------------------- tables

    def table_counts(self) -> None:
        one = self.long[(self.long.model == "mlp") & (self.long.operating_point == "tight")]
        lines = []
        for region, label in REGIONS.items():
            d = one[one.region == region]
            s, b = int(d.n_signal.sum()), int(d.n_background.sum())
            line = f"{label} & {REGION_LONG[region].split(', ')[1]} & {s:,} & {b:,} & {comma(s / b, 3)} \\\\"
            lines.append(line.replace(",", ".").replace("{.}", "{,}"))
        self.write(lines, "tab_dados.tex")

    def table_merit(self) -> None:
        long, lines = self.long, []
        for op in OPS:
            target = long[long.operating_point == op].target_pd.iloc[0]
            lines.append(f"\\multicolumn{{7}}{{l}}{{\\textbf{{{OP_LABELS[op]}}} "
                         f"($P_D^{{\\text{{ref}}}} = {comma(target * 100, 2)}\\%$)}} \\\\")
            best_fa = {r: long[(long.operating_point == op) & (long.region == r)].groupby("model").fa.mean().min()
                       for r in REGIONS}
            for model in MODELS:
                cells = [LABELS[model]]
                for region in REGIONS:
                    d = long[(long.model == model) & (long.region == region) & (long.operating_point == op)]
                    fa = pm(d.fa, 100, 2)
                    if np.isclose(d.fa.mean(), best_fa[region]):
                        fa = f"$\\mathbf{{{fa.strip('$')}}}$"
                    cells += [pm(d.pd, 100, 2), pm(d.sp, 100, 2), fa]
                lines.append(" & ".join(cells) + " \\\\")
            if op != OPS[-1]:
                lines.append("\\midrule")
        self.write(lines, "tab_figuras_merito.tex")

    def table_auc_cost(self) -> None:
        one, lines = self.long[self.long.operating_point == "tight"], []
        for model in MODELS:
            d = one[one.model == model]
            cells = [LABELS[model], f"{int(d.n_params.iloc[0]):,}".replace(",", ".")]
            for region in REGIONS:
                dr = d[d.region == region]
                cells += [pm(dr.auc_roc, 100, 3), pm(dr.val_sp, 100, 2)]
            cells += [pm(d.inference_us_per_event, 1, 3 if d.inference_us_per_event.mean() < 1 else 1),
                      pm(d.latency_ms, 1, 3 if d.latency_ms.mean() < 0.1 else 2)]
            lines.append(" & ".join(cells) + " \\\\")
        self.write(lines, "tab_auc_custo.tex")

    def table_paired(self) -> None:
        """FA(model) - FA(MLP) fold by fold, in percentage points; bold if the paired t-test rejects at 5%."""
        long, lines = self.long, []
        for region in REGIONS:
            lines.append(f"\\multicolumn{{5}}{{l}}{{\\textbf{{{REGION_LONG[region].capitalize()}}}}} \\\\")
            for model in [m for m in MODELS if m != "mlp"]:
                cells = [LABELS[model]]
                for op in OPS:
                    sel = (long.region == region) & (long.operating_point == op)
                    a = long[sel & (long.model == model)].set_index("fold").fa
                    b = long[sel & (long.model == "mlp")].set_index("fold").fa
                    diff = (a - b).dropna() * 100
                    txt = f"{comma(diff.mean(), 2)} \\pm {comma(diff.std(ddof=1), 2)}"
                    if abs(diff.mean()) > T_CRIT[len(diff) - 1] * diff.std(ddof=1) / np.sqrt(len(diff)):
                        txt = f"\\mathbf{{{txt}}}"
                    cells.append(f"${txt}$ \\,({int((diff < 0).sum())}/{len(diff)})")
                lines.append(" & ".join(cells) + " \\\\")
            if region != list(REGIONS)[-1]:
                lines.append("\\midrule")
        self.write(lines, "tab_pareado.tex")

    def pairwise_tests(self) -> pd.DataFrame:
        """
        For each pair of models, region and operating point: exact Wilcoxon signed-rank test on
        the 5 per-fold FA values, and exact McNemar test on the jets of the 5 validation folds
        pooled (each jet appears once), counting jets accepted by one model and rejected by the
        other. McNemar p-values are Holm-corrected per region over the pairs whose mean +- std
        intervals overlap.
        """
        rows = []
        for region in REGIONS:
            for op in OPS:
                d = self.long[(self.long.region == region) & (self.long.operating_point == op)]
                for a, b in itertools.combinations(MODELS, 2):
                    fa_a, fa_b = (d[d.model == m].set_index("fold").fa.sort_index() * 100 for m in (a, b))
                    only_a = only_b = 0
                    for fold in fa_a.index:
                        accept = {}
                        for m in (a, b):
                            threshold = d[(d.model == m) & (d.fold == fold)].threshold.iloc[0]
                            df = self.scores(m, region, fold).set_index("row_id").sort_index()
                            accept[m] = df.y_score >= threshold
                            jets = df.y_true == 0
                        only_a += int((accept[a] & ~accept[b] & jets).sum())
                        only_b += int((~accept[a] & accept[b] & jets).sum())
                    rows.append(dict(
                        region=region, op=op, a=a, b=b, fa_a=fa_a.mean(), fa_b=fa_b.mean(),
                        tied=abs(fa_a.mean() - fa_b.mean()) < fa_a.std(ddof=1) + fa_b.std(ddof=1),
                        wins_a=int((fa_a < fa_b).sum()), p_wilcoxon=wilcoxon(fa_a, fa_b, method="exact").pvalue,
                        only_a=only_a, only_b=only_b,
                        p_mcnemar=binomtest(only_a, only_a + only_b, 0.5).pvalue if only_a + only_b else 1.0))
        tests = pd.DataFrame(rows)
        tests["p_mcnemar_holm"] = np.nan
        for region in REGIONS:
            sel = (tests.region == region) & tests.tied
            tests.loc[sel, "p_mcnemar_holm"] = holm(tests.loc[sel, "p_mcnemar"].tolist())
        tests.to_csv(os.path.join(self.tab_dir, "testes_pareados.csv"), index=False)
        return tests

    def table_tests(self, tests: pd.DataFrame) -> None:
        short = {"mlp": "MLP", "kan": "KAN", "cnn1d": "CNN1D", "ftt": "FTT"}
        lines = []
        for region in REGIONS:
            lines.append(f"\\multicolumn{{9}}{{l}}{{\\textbf{{{REGION_LONG[region].capitalize()}}}}} \\\\")
            for a, b in itertools.combinations(list(short), 2):
                cells = [f"{short[a]} $\\times$ {short[b]}"]
                for op in OPS:
                    t = tests[(tests.region == region) & (tests.op == op) & (tests.a == a) & (tests.b == b)].iloc[0]
                    w = f"${f'{t.p_wilcoxon:.4f}'.rstrip('0').rstrip('.').replace('.', '{,}')}$ ({t.wins_a}/5)"
                    if not t.tied:
                        cells += [f"\\textcolor{{gray}}{{{w}}}", "\\textcolor{gray}{--}"]
                        continue
                    m = f"${fmt_p(t.p_mcnemar_holm)}$"
                    cells += [w, f"$\\mathbf{{{m.strip('$')}}}$" if t.p_mcnemar_holm < 0.05 else m]
                lines.append(" & ".join(cells) + " \\\\")
            if region != list(REGIONS)[-1]:
                lines.append("\\midrule")
        self.write(lines, "tab_testes.tex")

    # ------------------------------------------------------------------------------ figures

    def fig_rings(self) -> None:
        """Mean norm1 ring profile of electrons and jets."""
        fig, axes = plt.subplots(1, 2, figsize=(self.width, 2.3 * self.height_scale), sharey=True)
        for ax, region in zip(axes, REGIONS):
            X, y, _, _ = load_inputs(self.cfg, "mlp_rings", region)
            idx = np.arange(1, X.shape[1] + 1)
            ax.step(idx, X[y == 1].mean(0), where="mid", color=SIGNAL_COLOR, label=r"Elétrons ($Z\to ee$)")
            ax.step(idx, X[y == 0].mean(0), where="mid", color=BACKGROUND_COLOR, label="Jatos hadrônicos")
            ax.set_yscale("log")
            ax.set_ylim(1e-4, 1)
            start = 0
            for name, n in LAYERS:
                if start:
                    ax.axvline(start + 0.5, color=INK_2, lw=0.5, ls=":")
                ax.text(start + n / 2 + 0.5, 0.6, name, ha="center", va="top", fontsize=6.5, color=INK_2,
                        rotation=90 if n < 16 and name != "PS" else 0)
                start += n
            ax.set_xlim(0.5, 100.5)
            ax.set_xlabel("Índice do anel")
            ax.set_title(REGION_LONG[region].capitalize())
            ax.grid(axis="x", visible=False)
        axes[0].set_ylabel("Energia média (norm1)")
        fig.tight_layout(w_pad=1.0)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.08))
        self.save(fig, "perfil_aneis.pdf")

    def fig_loss(self) -> None:
        """Train and validation loss of each best model; dashed line at the epoch kept by validation SP."""
        fig, axes = plt.subplots(2, 5, figsize=(self.width, 3.4 * self.height_scale))
        for i, region in enumerate(REGIONS):
            for j, model in enumerate(MODELS):
                ax = axes[i, j]
                rec = self.best_record(model, region)
                hist = pd.read_csv(os.path.join(self.run_dir(model, region), "history",
                                                f"fold_{rec['fold']}_init_{rec['init']}.csv"))
                best_epoch = int(hist.loc[hist.val_sp.idxmax(), "epoch"])
                ax.plot(hist.epoch, hist.train_loss, color=INK, lw=1.0, label="Treino")
                ax.plot(hist.epoch, hist.val_loss, color=COLORS["mlp_rings"], lw=1.0, label="Validação")
                ax.axvline(best_epoch, color=INK_2, ls="--", lw=0.8)
                ax.set_yscale("log")
                ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
                ax.tick_params(labelsize=6.5)
                if i == 0:
                    ax.set_title(LABELS[model], fontsize=8)
                if j == 0:
                    ax.set_ylabel(f"{REGIONS[region]}\nBCE ponderada", fontsize=7.5)
                if i == 1:
                    ax.set_xlabel("Época", fontsize=7.5)
                ax.text(0.97, 0.95, f"f{rec['fold']}·i{rec['init']}", transform=ax.transAxes, ha="right",
                        va="top", fontsize=6, color=INK_2)
        handles, labels = axes[0, 0].get_legend_handles_labels()
        handles.append(plt.Line2D([], [], color=INK_2, ls="--", lw=0.8))
        labels.append("Época selecionada (máx. SP de validação)")
        fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.04))
        fig.tight_layout(h_pad=0.6, w_pad=0.4)
        self.save(fig, "curvas_loss.pdf")

    def fig_roc(self) -> None:
        fig, axes = plt.subplots(1, 2, figsize=(self.width, 2.7 * self.height_scale), sharey=True)
        for ax, region in zip(axes, REGIONS):
            for model in MODELS:
                y, s, _ = self.best_scores(model, region)
                fa, pd_, _ = roc_curve(y, s)
                ax.plot(fa * 100, pd_ * 100, color=COLORS[model], ls=LINESTYLES[model], lw=1.3, label=LABELS[model])
            for op in OPS:
                ax.axhline(self.cfg["operating_points"][op] * 100, color=INK_2, lw=0.5, ls=":")
            ax.text(0.02, 99.58, "Tight", fontsize=6, color=INK_2, va="bottom", transform=ax.get_yaxis_transform())
            ax.text(0.02, 99.86, "Very Loose", fontsize=6, color=INK_2, va="bottom", transform=ax.get_yaxis_transform())
            ax.set_xscale("log")
            ax.set_xlim(0.05 if region == "barrel" else 0.3, 20)
            ax.set_ylim(98.5, 100.02)
            ax.set_xlabel(r"$FA$ [%]")
            ax.set_title(REGION_LONG[region].capitalize())
        axes[0].set_ylabel(r"$P_D$ [%]")
        axes[1].legend(loc="lower right")
        fig.tight_layout(w_pad=1.0)
        self.save(fig, "roc_melhores.pdf")

    def fig_outputs(self) -> None:
        fig, axes = plt.subplots(2, 5, figsize=(self.width, 3.3 * self.height_scale), sharey="row")
        bins = np.linspace(0, 1, 41)
        long = self.long
        for i, region in enumerate(REGIONS):
            for j, model in enumerate(MODELS):
                ax = axes[i, j]
                y, s, rec = self.best_scores(model, region)
                for cls, color in ((1, SIGNAL_COLOR), (0, BACKGROUND_COLOR)):
                    h, _ = np.histogram(s[y == cls], bins=bins, density=True)
                    ax.stairs(np.where(h > 0, h, np.nan), bins, baseline=None, color=color, lw=1.0)
                threshold = long[(long.model == model) & (long.region == region) & (long.fold == rec["fold"])
                                 & (long.operating_point == "tight")].threshold.iloc[0]
                ax.axvline(threshold, color=INK, ls="--", lw=0.7)
                ax.set_yscale("log")
                ax.tick_params(labelsize=6.5)
                ax.set_xticks([0, 0.5, 1])
                if i == 0:
                    ax.set_title(LABELS[model], fontsize=8)
                if j == 0:
                    ax.set_ylabel(f"{REGIONS[region]}\nDensidade", fontsize=7.5)
                if i == 1:
                    ax.set_xlabel("Saída da rede", fontsize=7.5)
        handles = [plt.Line2D([], [], color=SIGNAL_COLOR), plt.Line2D([], [], color=BACKGROUND_COLOR),
                   plt.Line2D([], [], color=INK, ls="--", lw=0.7)]
        fig.legend(handles, ["Elétrons", "Jatos hadrônicos", "Corte Tight"], loc="upper center", ncol=3,
                   bbox_to_anchor=(0.5, 1.04))
        fig.tight_layout(h_pad=0.6, w_pad=0.3)
        self.save(fig, "distribuicao_saida.pdf")

    def fig_fa_ops(self) -> None:
        fig, axes = plt.subplots(1, 2, figsize=(self.width, 2.5 * self.height_scale))
        x = np.arange(len(OPS))
        offsets = np.linspace(-0.24, 0.24, len(MODELS))
        for ax, region in zip(axes, REGIONS):
            for off, model in zip(offsets, MODELS):
                g = self.long[(self.long.model == model) & (self.long.region == region)].groupby("operating_point").fa
                mean, std = g.mean().reindex(OPS) * 100, g.std(ddof=1).reindex(OPS) * 100
                ax.errorbar(x + off, mean, yerr=std, fmt=MARKERS[model], color=COLORS[model], ms=4.5, capsize=2,
                            elinewidth=1, mec="white", mew=0.5, label=LABELS[model])
            ax.set_xticks(x, [OP_LABELS[o] for o in OPS])
            ax.set_xlim(-0.5, len(OPS) - 0.5)
            ax.tick_params(axis="x", which="minor", bottom=False, top=False)
            ax.set_ylabel(r"$FA$ [%]")
            ax.set_ylim(bottom=0)
            ax.set_title(REGION_LONG[region].capitalize())
            ax.grid(axis="x", visible=False)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.tight_layout(w_pad=1.5)
        fig.legend(handles, labels, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.07))
        self.save(fig, "fa_pontos_operacao.pdf")

    def fig_cost(self) -> None:
        fig, axes = plt.subplots(1, 2, figsize=(self.width, 2.4 * self.height_scale))
        for ax, region in zip(axes, REGIONS):
            d = self.long[(self.long.region == region) & (self.long.operating_point == "tight")]
            for model in MODELS:
                dm = d[d.model == model]
                t, fa = dm.inference_us_per_event.mean(), dm.fa.mean() * 100
                ax.errorbar(t, fa, yerr=dm.fa.std(ddof=1) * 100, fmt=MARKERS[model], color=COLORS[model], ms=5.5,
                            capsize=2, mec="white", mew=0.5)
                left = model == "ftt"
                ax.annotate(LABELS[model], (t, fa), xytext=(-6 if left else 6, 0), textcoords="offset points",
                            fontsize=7, color=INK, ha="right" if left else "left", va="center")
            ax.set_xscale("log")
            ax.set_xlim(0.01, 200)
            ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",")))
            ax.set_xlabel(r"Tempo de inferência em lote [$\mu$s/evento]")
            ax.set_ylabel(r"$FA$ Tight [%]")
            ax.set_title(REGION_LONG[region].capitalize())
        fig.tight_layout(w_pad=1.5)
        self.save(fig, "custo_desempenho.pdf")


def comma(x: float, decimals: int) -> str:
    """Decimal comma, as in Portuguese text."""
    return f"{x:.{decimals}f}".replace(".", "{,}")


def pm(values: pd.Series, scale: float, decimals: int) -> str:
    return f"${comma(values.mean() * scale, decimals)} \\pm {comma(values.std(ddof=1) * scale, decimals)}$"


def fmt_p(p: float) -> str:
    return "<0{,}001" if p < 1e-3 else comma(p, 3)


def holm(pvalues: List[float]) -> List[float]:
    order = np.argsort(pvalues)
    adjusted, running = np.empty(len(pvalues)), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(pvalues) - rank) * pvalues[i]))
        adjusted[i] = running
    return adjusted.tolist()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=None)
    parser.add_argument("--data-path", default=None)
    parser.add_argument("--out", default=None, help="defaults to results_dir")
    parser.add_argument("--width", type=float, default=7.16, help="figure width in inches")
    parser.add_argument("--height-scale", type=float, default=1.0)
    parser.add_argument("--skip-rings", action="store_true", help="skip the ring profile (reads the dataset)")
    args = parser.parse_args()

    cfg = load_config(args.config) if args.config else load_config()
    if args.data_path:
        cfg["data_path"] = args.data_path
    analysis = Analysis(cfg, args.out or cfg["results_dir"], args.width, args.height_scale)
    analysis.table_counts()
    analysis.table_merit()
    analysis.table_auc_cost()
    analysis.table_paired()
    analysis.table_tests(analysis.pairwise_tests())
    analysis.fig_loss()
    analysis.fig_roc()
    analysis.fig_outputs()
    analysis.fig_fa_ops()
    analysis.fig_cost()
    if not args.skip_rings:
        analysis.fig_rings()


if __name__ == "__main__":
    main()
