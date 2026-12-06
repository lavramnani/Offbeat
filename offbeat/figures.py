"""Render the report and README figures.

Every figure is drawn at its printed size (NeurIPS text width, 5.5 in) with 8 pt
text, so it can be included at ``width=\\linewidth`` and its labels stay close to
the size of the main text. Result figures read ``results/benchmark.json`` (written
by ``offbeat.aggregate``), so they always match the tables.

* ``architecture.png``: forward pass with tensor shapes (needs no results).
* ``training.png``: Offbeat loss curves and validation AUROC of the neural models.
* ``experiments.png``: (a) training-set size, (b) augmentation ablation.
* ``attention.png``: CLS attention rollout over leads II and V2 (needs the
  ``attention`` experiment stage's ``attention.npz`` and the prepared test split).

Example: python -m offbeat.figures --output figures
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Headless backend, selected before pyplot is imported.
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

from offbeat.data import LABELS, LEADS, SAMPLE_RATE  # noqa: E402

WIDTH = 5.5  # inches: NeurIPS text width
STYLE = {"font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7.5,
         "ytick.labelsize": 7.5, "legend.fontsize": 7.5, "axes.spines.top": False,
         "axes.spines.right": False, "savefig.dpi": 300}
COLORS = {"transformer": "#1f4e9a", "cnn": "#d1792b", "bilstm": "#3a8f5c", "logistic": "#7f7f7f"}
NAMES = {"transformer": "Offbeat", "cnn": "CNN + pooling", "bilstm": "CNN + BiLSTM"}
INK = "#1b2a41"
STRIDE = 8  # Input samples per token.


# -----------------------------------------------------------------------------
# Drawing helpers
# -----------------------------------------------------------------------------

def box(ax, x, y, width, height, title, lines, color):
    ax.add_patch(FancyBboxPatch((x, y), width, height, boxstyle="round,pad=0.015,rounding_size=0.05",
                                facecolor=color, edgecolor="#9aa7b8", linewidth=0.6))
    ax.text(x + width / 2, y + height - 0.13, title, ha="center", va="top", fontsize=8, weight="bold")
    ax.text(x + width / 2, y + height - 0.33, "\n".join(lines), ha="center", va="top", fontsize=7.2,
            linespacing=1.35)


def arrow(ax, start, end, **style):
    ax.annotate("", xy=end, xytext=start,
                arrowprops={"arrowstyle": "-|>", "lw": 0.8, "color": "#38546b", "shrinkA": 0,
                            "shrinkB": 0, "mutation_scale": 8, **style})


# -----------------------------------------------------------------------------
# Figures
# -----------------------------------------------------------------------------

def architecture(output):
    with plt.rc_context(STYLE):
        fig = plt.figure(figsize=(WIDTH, 2.3))
        ax = fig.add_axes((0, 0, 1, 1))
        ax.set(xlim=(0, WIDTH), ylim=(0, 2.3))
        ax.axis("off")
        # Coordinates are in inches on the printed canvas. Top row: the forward pass,
        # one (x, width, title, lines, fill) box per stage.
        top, height = 1.2, 1.06
        boxes = [
            (0.03, 0.94, "Input ECG", ["12 leads × T", "T = 250–1,000", "samples, 100 Hz"], "#eef2f6"),
            (1.11, 1.12, "CNN front end", ["3 × Conv1d–BN–ReLU", "kernels 7, 5, 5", "stride 2 each",
                                           "channels 64, 128, 128"], "#dbefeb"),
            (2.37, 0.88, "Tokens", ["⌈T/8⌉ × 128", "prepend [CLS]", "+ learned", "positions"], "#e2edf9"),
            (3.39, 1.04, "Transformer", ["4 encoder layers", "4 heads, width 128", "feed-forward 512",
                                         "pre-LayerNorm"], "#d6e3f8"),
            (4.57, 0.90, "Output head", ["[CLS] vector", "LayerNorm", "Linear 128 → 5", "5 sigmoids",
                                         "ŷ ∈ [0, 1]⁵"], "#f8ead8"),
        ]
        for i, (x, w, title, lines, color) in enumerate(boxes):
            box(ax, x, top, w, height, title, lines, color)
            if i < len(boxes) - 1:
                arrow(ax, (x + w + 0.02, top + height / 2), (boxes[i + 1][0] - 0.02, top + height / 2))
        # One encoder layer, expanded.
        layer_y, layer_h = 0.08, 0.62
        ax.add_patch(FancyBboxPatch((2.37, layer_y), 3.10, layer_h + 0.12,
                                    boxstyle="round,pad=0.015,rounding_size=0.05", facecolor="#f4f7fc",
                                    edgecolor="#9aa7b8", linewidth=0.6, linestyle=(0, (3, 2))))
        ax.text(2.44, layer_y + layer_h + 0.05, "One encoder layer (× 4)", fontsize=7.2, va="top",
                weight="bold")
        steps = [("Layer-\nNorm", 0.5), ("4-head\nself-attention", 0.76), ("+", 0.22), ("Layer-\nNorm", 0.5),
                 ("Feed-forward\n128→512→128", 0.84), ("+", 0.22)]
        x = 2.45
        centers = []
        for label, w in steps:
            radius = 0.03 if label != "+" else 0.1
            ax.add_patch(FancyBboxPatch((x, layer_y + 0.06), w - 0.06, 0.34,
                                        boxstyle=f"round,pad=0.01,rounding_size={radius}",
                                        facecolor="white", edgecolor="#9aa7b8", linewidth=0.6))
            ax.text(x + (w - 0.06) / 2, layer_y + 0.23, label, ha="center", va="center", fontsize=6.8,
                    linespacing=1.1)
            centers.append((x, x + w - 0.06))
            x += w
        for (_, right), (left, _) in zip(centers[:-1], centers[1:]):
            arrow(ax, (right, layer_y + 0.23), (left, layer_y + 0.23))
        # Residual connections skip each sublayer.
        for start, end in ((0, 2), (3, 5)):
            sx = centers[start][0] - 0.02
            ex = (centers[end][0] + centers[end][1]) / 2
            ax.plot([sx, sx, ex], [layer_y + 0.23, layer_y + 0.5, layer_y + 0.5], color="#38546b", lw=0.7)
            arrow(ax, (ex, layer_y + 0.5), (ex, layer_y + 0.4))
        ax.plot([3.91, 3.91], [top, layer_y + layer_h + 0.13], color="#9aa7b8", lw=0.7, linestyle=(0, (3, 2)))
        # Baselines share the front end.
        ax.text(0.05, 0.8, "Baselines keep the CNN front end and\nreplace tokens + Transformer with:",
                fontsize=7.2, va="top", linespacing=1.3)
        ax.text(0.12, 0.43, "• mean pooling → Linear 128 → 5\n• 2-layer BiLSTM (128 per direction)"
                "\n   → Linear 256 → 5", fontsize=7.2, va="top", linespacing=1.35)
        fig.savefig(output)
        plt.close(fig)


def training(benchmark, output):
    final = benchmark["final"]["models"]
    with plt.rc_context(STYLE):
        fig, (loss, auc) = plt.subplots(1, 2, figsize=(WIDTH, 1.9), layout="constrained")
        # The first seed is drawn solid and the other seeds faded, in both panels.
        for i, run in enumerate(final["transformer"]["training"]):
            epochs = [row["epoch"] for row in run["history"]]
            alpha, width = (1.0, 1.1) if i == 0 else (0.45, 0.8)
            loss.plot(epochs, [row["train_loss"] for row in run["history"]], color="#175d55", alpha=alpha,
                      lw=width, label="Training" if i == 0 else None)
            loss.plot(epochs, [row["validation_loss"] for row in run["history"]], color="#a0642a", alpha=alpha,
                      lw=width, label="Validation" if i == 0 else None)
            # Open circle: the epoch whose checkpoint was kept.
            loss.plot(run["best_epoch"], run["history"][run["best_epoch"] - 1]["validation_loss"], "o",
                      ms=3.5, mfc="white", mec="#a0642a", alpha=alpha)
        loss.set(xlabel="Epoch", ylabel="Weighted BCE", title="(a) Offbeat loss, 3 seeds")
        loss.legend(frameon=False)
        for model in ("cnn", "bilstm", "transformer"):
            if model not in final:
                continue
            for i, run in enumerate(final[model]["training"]):
                auc.plot([row["epoch"] for row in run["history"]],
                         [row["validation_auroc"] for row in run["history"]], color=COLORS[model],
                         lw=1.0 if i == 0 else 0.7, alpha=1.0 if i == 0 else 0.45,
                         label=NAMES[model] if i == 0 else None)
        values = [row["validation_auroc"] for m in final if "training" in final[m]
                  for run in final[m]["training"] for row in run["history"]]
        # Show the informative top of the curves; epoch-1 values can sit far below.
        auc.set_ylim(max(min(values) - 0.005, max(values) - 0.08), max(values) + 0.004)
        auc.set(xlabel="Epoch", ylabel="Validation macro-AUROC", title="(b) Validation AUROC, all seeds")
        auc.legend(frameon=False, loc="lower right")
        for ax in (loss, auc):
            ax.grid(axis="y", alpha=0.25, lw=0.5)
            ax.xaxis.get_major_locator().set_params(integer=True)
        fig.savefig(output)
        plt.close(fig)


def experiments(benchmark, output):
    with plt.rc_context(STYLE):
        fig, (size, ablation) = plt.subplots(1, 2, figsize=(WIDTH, 1.95), layout="constrained",
                                             gridspec_kw={"width_ratios": (1, 1.15)})
        for model, items in benchmark.get("fraction", {}).items():
            fractions = sorted(items, key=float)
            x = [100 * float(f) for f in fractions]
            size.plot(x, [items[f]["test_macro_auroc"] for f in fractions], "o-", color=COLORS[model],
                      ms=3.5, lw=1.1, label=NAMES[model])
        size.set_xscale("log")
        size.set_xticks([10, 25, 50, 100], ["10", "25", "50", "100"])
        size.minorticks_off()
        size.set(xlabel="Training patients used (%)", ylabel="Test macro-AUROC", title="(a) Training-set size")
        # Headroom above the curves keeps the legend clear of the data points.
        values = [v["test_macro_auroc"] for items in benchmark.get("fraction", {}).values()
                  for v in items.values()]
        if values:
            size.set_ylim(min(values) - 0.004, max(values) + 0.014)
        size.legend(frameon=False, loc="upper left", ncol=2, columnspacing=1.0, handlelength=1.5)
        size.grid(alpha=0.25, lw=0.5)
        rows = benchmark.get("ablation", {})
        names = {"none": "No augmentation", "no-crop": "Without crop", "no-scale": "Without scaling",
                 "no-noise": "Without noise", "no-wander": "Without wander"}
        order = [n for n in names if n in rows]
        deltas = [rows[n]["test_delta_vs_all"] for n in order]
        y = np.arange(len(order))[::-1]
        # Grey band: the seed-to-seed SD of Offbeat's test macro-AUROC, for scale.
        spread = benchmark["final"]["models"]["transformer"]["test"]["macro_auroc"].get("std")
        if spread:
            ablation.axvspan(-spread, spread, color="#d9d9d9", alpha=0.6, lw=0)
        ablation.barh(y, deltas, color=[COLORS["transformer"] if d < 0 else "#8fb0de" for d in deltas],
                      height=0.55)
        ablation.axvline(0, color=INK, lw=0.7)
        ablation.set_yticks(y, order and [names[n] for n in order])
        limit = max([abs(d) for d in deltas] + [spread or 0]) * 1.25 or 0.01
        ablation.set_xlim(-limit, limit)
        ablation.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4, symmetric=True))
        ablation.xaxis.set_major_formatter(
            matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:+.3f}" if v else "0"))
        ablation.set(xlabel="Test macro-AUROC change vs. all"
                            + ("\n(grey: ±1 SD across seeds)" if spread else ""),
                     title="(b) Augmentation ablation")
        ablation.grid(axis="x", alpha=0.25, lw=0.5)
        fig.savefig(output)
        plt.close(fig)


def attention(npz, data, output, seconds=10, leads=("II", "V2"), row_height=0.78, classes=None):
    """Plot saved attention rollout; ``classes`` keeps only records with those reference labels."""
    saved = dict(np.load(npz))
    if classes is not None:
        keep = [i for i, y in enumerate(saved["labels"])
                if any(y[LABELS.index(c)] for c in classes)]
        for key in ("ecg_ids", "rollout", "labels", "scores"):
            saved[key] = saved[key][keep]
    with np.load(data / "test_metadata.npz") as meta:
        lookup = {int(e): i for i, e in enumerate(meta["ecg_ids"])}
    signals = np.load(data / "test_signals.npy", mmap_mode="r")
    rows = len(saved["ecg_ids"])
    samples = seconds * SAMPLE_RATE
    time = np.arange(samples) / SAMPLE_RATE
    lead_index = [LEADS.index(lead.upper()) for lead in leads]
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(rows, 1, figsize=(WIDTH, row_height * rows + 0.35), sharex=True,
                                 layout="constrained", squeeze=False)
        for ax, ecg, weights, labels, scores in zip(axes[:, 0], saved["ecg_ids"], saved["rollout"],
                                                    saved["labels"], saved["scores"]):
            signal = np.asarray(signals[lookup[int(ecg)]])[lead_index, :samples]
            # Token i is drawn over input samples STRIDE * i to STRIDE * (i + 1) - 1.
            per_sample = np.repeat(weights, STRIDE)[:samples]
            # Stretch each record's attention between its own minimum and maximum.
            per_sample = (per_sample - per_sample.min()) / max(np.ptp(per_sample), 1e-12)
            # Draw the second lead below the first, each centered on its median.
            span = max(np.ptp(signal[0]), np.ptp(signal[1]), 0.5)
            traces = [signal[0] - np.median(signal[0]), signal[1] - np.median(signal[1]) - 1.1 * span]
            bottom = traces[1].min() - 0.1 * span
            top = traces[0].max() + 0.1 * span
            ax.imshow(per_sample[None], aspect="auto", cmap="Oranges", vmin=0, vmax=1.3,
                      alpha=0.6, extent=(0, samples / SAMPLE_RATE, bottom, top), interpolation="nearest")
            for name, trace in zip(leads, traces):
                ax.plot(time, trace, color=INK, lw=0.55)
                ax.text(-0.08, np.median(trace), name, ha="right", va="center", fontsize=7)
            ax.set_ylim(bottom, top)
            ax.set_yticks([])
            ax.spines[["left"]].set_visible(False)
            reference = ", ".join(l for l, y in zip(LABELS, labels) if y)
            predicted = ", ".join(l for l, s, t in zip(LABELS, scores, saved["thresholds"]) if s >= t) or "none"
            ax.set_title(f"ECG {int(ecg)} · reference {reference} · predicted {predicted}", loc="left",
                         fontsize=7.5)
        axes[-1, 0].set_xlabel("Time (s). Shading: [CLS] attention rollout per token (darker = more), "
                               "scaled within each record")
        fig.savefig(output)
        plt.close(fig)


# -----------------------------------------------------------------------------
# Command line
# -----------------------------------------------------------------------------

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=Path("figures"))
    parser.add_argument("--benchmark", type=Path, default=Path("results/benchmark.json"))
    parser.add_argument("--attention", type=Path, default=Path("runs/study/final/attention.npz"))
    parser.add_argument("--data", type=Path, default=Path("data/prepared"))
    args = parser.parse_args(argv)
    args.output.mkdir(parents=True, exist_ok=True)
    architecture(args.output / "architecture.png")
    written = ["architecture.png"]
    benchmark = json.loads(args.benchmark.read_text()) if args.benchmark.exists() else {}
    if "final" in benchmark:
        training(benchmark, args.output / "training.png")
        written.append("training.png")
        if "fraction" in benchmark or "ablation" in benchmark:
            experiments(benchmark, args.output / "experiments.png")
            written.append("experiments.png")
    if args.attention.exists():
        attention(args.attention, args.data, args.output / "attention.png")
        # Shorter rows for the 8-page report; the README uses the full-height version.
        attention(args.attention, args.data, args.output / "attention_compact.png", row_height=0.55,
                  classes=("MI", "CD", "HYP"))
        written += ["attention.png", "attention_compact.png"]
    print("wrote", ", ".join(written), "to", args.output)


if __name__ == "__main__":
    main()
