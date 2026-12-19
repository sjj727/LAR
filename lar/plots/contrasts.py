"""Fold-average and RMS-normalize the saved coefficient surfaces."""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from typing import Dict, Mapping, Tuple
import numpy as np

TASKS: Tuple[Tuple[str, str], ...] = (
    ("wiki_pythia1b", "WikiMIA"),
    ("ai_deepseek7b", "AI detection"),
)

STATE_NAMES = (
    "Log probability",
    "Context contrast",
    "Standardized likelihood",
    "Standardized contrast",
    "Local slope",
)

STATE_SYMBOLS = (
    r"$\ell$",
    r"$\delta$",
    r"$z$",
    r"$z_\delta$",
    r"$\dot z$",
)


def symmetric_limit(values: np.ndarray, percentile: float = 98.0) -> float:
    limit = float(np.percentile(np.abs(values), percentile))
    return max(limit, 1e-8)


def heatmap(
    ax: mpl.axes.Axes,
    surface: np.ndarray,
    limit: float,
    title: str,
    show_y: bool,
) -> mpl.image.AxesImage:
    image = ax.imshow(
        surface,
        origin="lower",
        extent=(0.0, 1.0, 0.0, 1.0),
        aspect="auto",
        cmap="RdBu_r",
        vmin=-limit,
        vmax=limit,
        interpolation="bilinear",
    )
    if np.nanmin(surface) < 0.0 < np.nanmax(surface):
        ax.contour(
            np.linspace(0.0, 1.0, surface.shape[1]),
            np.linspace(0.0, 1.0, surface.shape[0]),
            surface,
            levels=[0.0],
            colors="#303030",
            linewidths=0.45,
            alpha=0.75,
        )
    ax.set_title(title, pad=4)
    ax.set_xticks([0.0, 0.5, 1.0])
    ax.set_yticks([0.0, 0.5, 1.0])
    if ax.get_subplotspec().rowspan.start == 0:
        ax.set_xticklabels([])
    if show_y:
        ax.set_ylabel("Context scale, $u$")
    else:
        ax.set_yticklabels([])
    ax.spines["top"].set_visible(True)
    ax.spines["right"].set_visible(True)
    for spine in ax.spines.values():
        spine.set_linewidth(0.55)
        spine.set_color("#4A4A4A")
    return image


def render_contrast_figure(
    results: Mapping[str, Mapping[str, np.ndarray]],
    coordinates: Tuple[int, ...],
    filename: str,
    output_dir: Path,
) -> None:
    fig, axes = plt.subplots(
        2,
        len(coordinates),
        figsize=(7.25 if len(coordinates) == 3 else 7.5, 4.25),
        constrained_layout=True,
    )
    if len(coordinates) == 1:
        axes = axes[:, None]
    normalized_by_task: Dict[str, np.ndarray] = {}
    all_normalized = []
    for key, _ in TASKS:
        surfaces = results[key]["contrasts"].mean(axis=0)
        selected = []
        for coordinate in coordinates:
            surface = surfaces[coordinate]
            strength = float(np.sqrt(np.mean(np.square(surface))))
            selected.append(surface / max(strength, 1e-8))
        normalized_by_task[key] = np.asarray(selected)
        all_normalized.append(normalized_by_task[key])
    limit = symmetric_limit(np.concatenate(all_normalized, axis=0), 98.5)

    image = None
    for row, (key, row_label) in enumerate(TASKS):
        for column, coordinate in enumerate(coordinates):
            title = (
                STATE_NAMES[coordinate]
                if len(coordinates) <= 3
                else STATE_SYMBOLS[coordinate]
            )
            image = heatmap(
                axes[row, column],
                normalized_by_task[key][column],
                limit,
                title if row == 0 else "",
                show_y=column == 0,
            )
        axes[row, 0].text(
            -0.43 if len(coordinates) == 3 else -0.58,
            0.5,
            row_label,
            transform=axes[row, 0].transAxes,
            ha="center",
            va="center",
            rotation=90,
            fontsize=9,
        )
    colorbar = fig.colorbar(
        image,
        ax=axes,
        location="right",
        shrink=0.84,
        pad=0.015,
    )
    colorbar.set_label("High-minus-low contrast / RMS")
    fig.supxlabel("Relative text position, $v$")
    fig.savefig(
        output_dir / f"{filename}.pdf",
        bbox_inches="tight",
    )
    fig.savefig(
        output_dir / f"{filename}.png",
        bbox_inches="tight",
        dpi=300,
    )
    plt.close(fig)
