"""Plot Figure 1 (channel and array-support restrictions) in pure Matplotlib."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from lar.io_utils import load_csv
from lar.plots.style import panel_label, save, setup_style

STATE_LABELS = {
    "raw": "Raw",
    "raw_bos": "+BOS",
    "standardized": "+Std",
    "calibrated": "+Slope",
}
STATE_ORDER = ("raw", "raw_bos", "standardized", "calibrated")
ARRAY_LABELS = {
    "boundary": "Full context",
    "interior": "Shorter context",
    "complete": "Complete array",
}
ARRAY_ORDER = ("boundary", "interior", "complete")
COLORS = {"wikimia": "#277DA1", "aidetect": "#D1495B"}


def plot_mechanism(table_dir: Path, output_dir: Path) -> None:
    setup_style()
    state_rows = load_csv(table_dir / "state_restrictions.csv")
    array_rows = load_csv(table_dir / "array_restrictions.csv")

    fig, axes = plt.subplots(2, 2, figsize=(7.6, 5.6))

    for col, order in enumerate(("first", "second")):
        ax = axes[0, col]
        for task, label in (("wikimia", "WikiMIA (Pythia-1B)"), ("aidetect", "AI detection (DeepSeek-7B)")):
            vals = {}
            for r in state_rows:
                if r["task"] == task and r["order"] == order:
                    vals[r["variant"]] = float(r["auc"])
            xs = np.arange(len(STATE_ORDER))
            ys = [vals[k] for k in STATE_ORDER]
            ax.plot(xs, ys, marker="o", color=COLORS[task], label=label, lw=1.8)
        ax.set_xticks(np.arange(len(STATE_ORDER)))
        ax.set_xticklabels([STATE_LABELS[k] for k in STATE_ORDER])
        ax.set_ylabel("Five-fold OOF AUC")
        ax.set_title("LAR-1 channels" if order == "first" else "LAR-2 channels")
        ax.set_ylim(0.75, 1.01)
        ax.grid(True, axis="y", alpha=0.4)
        panel_label(ax, "A" if col == 0 else "B")
        if col == 0:
            ax.legend(frameon=False, loc="lower right")

    for col, order in enumerate(("first", "second")):
        ax = axes[1, col]
        xs = np.arange(len(ARRAY_ORDER))
        width = 0.34
        for idx, (task, label) in enumerate((("wikimia", "WikiMIA (Pythia-1B)"), ("aidetect", "AI detection (DeepSeek-7B)"))):
            vals = {}
            for r in array_rows:
                if r["task"] == task and r["order"] == order:
                    vals[r["restriction"]] = float(r["auc"])
            ys = [vals[k] for k in ARRAY_ORDER]
            offset = -width / 2 if idx == 0 else width / 2
            ax.bar(xs + offset, ys, width=width, color=COLORS[task], label=label, alpha=0.9)
        ax.set_xticks(xs)
        ax.set_xticklabels([ARRAY_LABELS[k] for k in ARRAY_ORDER])
        ax.set_ylabel("Five-fold OOF AUC")
        ax.set_title("LAR-1 array support" if order == "first" else "LAR-2 array support")
        ax.set_ylim(0.75, 1.01)
        ax.grid(True, axis="y", alpha=0.4)
        panel_label(ax, "C" if col == 0 else "D")

    fig.tight_layout()
    save(fig, "figure_mechanism", output_dir)
