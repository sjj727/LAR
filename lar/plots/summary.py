"""Plot saved AUCs without running or importing the estimator."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from lar.config import FIXED
from lar.plots.style import panel_label, save

COLORS = {
    "baseline": "#5B6573",
    "boundary": "#7B7B7B",
    "first": "#277DA1",
    "second": "#D1495B",
    "oracle": "#2A9D6F",
    "wikimia": "#277DA1",
    "aidetect": "#D1495B",
}
MARKERS = {"first": "o", "second": "s", "oracle": "^"}


def transfer(table_dir: Path, output_dir: Path) -> None:
    data = pd.read_csv(table_dir / "transfer_results.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7.25, 3.15))
    wiki = data[
        data.task.eq("wikimia")
        & data.order.eq("second")
        & data.analysis.eq("within_length")
    ].copy()
    wiki["order_index"] = wiki.test_group.astype(int)
    wiki = wiki.sort_values("order_index")
    cross = data[
        data.task.eq("wikimia")
        & data.order.eq("second")
        & data.analysis.eq("cross_length")
    ]
    labels = [f"Within {value}" for value in wiki.test_group] + [
        "Short to long",
        "Long to short",
    ]
    values = wiki.auc.tolist() + [
        cross[cross.train_group.eq("32+64")].auc.iloc[0],
        cross[cross.train_group.eq("128+256")].auc.iloc[0],
    ]
    axes[0].bar(
        np.arange(len(values)),
        values,
        color=[COLORS["wikimia"]] * 4 + ["#5B6573", "#8A817C"],
    )
    axes[0].set_xticks(np.arange(len(values)))
    axes[0].set_xticklabels(labels, rotation=28, ha="right")
    axes[0].set_ylim(0.72, 1.01)
    axes[0].set_ylabel("LAR-2 AUC")
    axes[0].set_title("Transfer across WikiMIA length groups")
    axes[0].grid(axis="y")
    panel_label(axes[0], "A")

    ai = data[
        data.task.eq("aidetect") & data.order.eq("second")
    ].copy()
    domains = ["writing", "xsum", "essay", "yelp"]
    x = np.arange(4)
    within = [
        ai[
            ai.analysis.eq("within_domain") & ai.test_group.eq(domain)
        ].auc.iloc[0]
        for domain in domains
    ]
    held = [
        ai[
            ai.analysis.eq("leave_one_domain_out")
            & ai.test_group.eq(domain)
        ].auc.iloc[0]
        for domain in domains
    ]
    axes[1].plot(
        x,
        within,
        marker="o",
        color=COLORS["first"],
        label="Within-domain OOF",
    )
    axes[1].plot(
        x,
        held,
        marker="s",
        color=COLORS["second"],
        label="Leave-one-domain-out",
    )
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(
        ["Writing", "XSum", "Essay", "Yelp"]
    )
    axes[1].set_ylim(0.88, 1.01)
    axes[1].set_ylabel("LAR-2 AUC")
    axes[1].set_title("Transfer across text domains")
    axes[1].grid(axis="y")
    axes[1].legend(frameon=False)
    panel_label(axes[1], "B")
    fig.tight_layout()
    save(fig, "figure_transfer", output_dir)


def sample_size(table_dir: Path, output_dir: Path) -> None:
    data = pd.read_csv(table_dir / "sample_size_results.csv")
    summary = (
        data.groupby(["task", "requested_n", "method"])
        .auc.agg(
            median="median",
            lower=lambda x: x.quantile(0.10),
            upper=lambda x: x.quantile(0.90),
        )
        .reset_index()
    )
    fig, axes = plt.subplots(1, 2, figsize=(7.25, 3.0))
    for ax, task, title, label in (
        (axes[0], "wikimia", "WikiMIA membership inference", "A"),
        (axes[1], "aidetect", "AI-generated text detection", "B"),
    ):
        current = summary[summary.task.eq(task)]
        for method in ("boundary", "first", "second"):
            selected = current[current.method.eq(method)].sort_values(
                "requested_n"
            )
            ax.plot(
                selected.requested_n,
                selected["median"],
                marker=MARKERS.get(method, "D"),
                color=COLORS[method],
                label={
                    "boundary": "Full-context only",
                    "first": "LAR-1",
                    "second": "LAR-2",
                }[method],
            )
            ax.fill_between(
                selected.requested_n,
                selected.lower,
                selected.upper,
                color=COLORS[method],
                alpha=0.12,
                linewidth=0,
            )
        ax.set_xlabel("Number of labeled texts")
        ax.set_ylabel("Test AUC")
        ax.set_ylim((0.55, 0.97) if task == "wikimia" else (0.78, 1.00))
        ax.set_title(title)
        ax.grid(axis="y")
        panel_label(ax, label)
    axes[0].legend(frameon=False, loc="lower right")
    fig.tight_layout()
    save(fig, "figure_sample_size", output_dir)


def simulation(table_dir: Path, output_dir: Path) -> None:
    data = pd.read_csv(
        table_dir / "simulation_results.csv", keep_default_na=False
    )
    summary = (
        data.groupby(["scenario", "strength", "method"])
        .auc.agg(mean="mean", sd="std")
        .reset_index()
    )
    scenarios = [
        ("first_order", "Marginal mean shift"),
        ("nonlinear", "Marginal scale shift"),
        ("dependence", "Dependence-only shift"),
        ("variable_length", "Variable text length"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(7.25, 5.2))
    for ax, (scenario, title), label in zip(
        axes.flat, scenarios, ("A", "B", "C", "D")
    ):
        current = summary[summary.scenario.eq(scenario)]
        for method in ("first", "second", "oracle"):
            selected = current[current.method.eq(method)].sort_values(
                "strength"
            )
            ax.errorbar(
                selected.strength,
                selected["mean"],
                yerr=selected.sd,
                marker=MARKERS[method],
                color=COLORS[method],
                capsize=2,
                label={
                    "first": "LAR-1",
                    "second": "LAR-2",
                    "oracle": "Oracle",
                }[method],
            )
        ax.axhline(0.5, color="#777777", linewidth=0.7, linestyle="--")
        ax.set_xlabel("Signal strength")
        ax.set_ylabel("Test AUC")
        ax.set_ylim(0.43, 1.02)
        ax.set_title(title)
        ax.grid(axis="y")
        panel_label(ax, label)
    null = summary[summary.scenario.eq("null")]
    null_text = ", ".join(
        f"{row.method}={row['mean']:.2f}"
        for _, row in null.iterrows()
    )
    fig.text(
        0.51,
        0.005,
        f"Null control mean AUC: {null_text}.",
        ha="center",
        fontsize=8,
    )
    axes[0, 0].legend(frameon=False)
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    save(fig, "figure_simulation", output_dir)


def stability(table_dir: Path, output_dir: Path) -> None:
    data = pd.read_csv(table_dir / "stability_results.csv")
    parameters = [
        ("r_basis", "Context basis"),
        ("u_basis", "Position basis"),
        ("state_frequencies", "Channel basis"),
        ("quadratic_rank", "Squared projections"),
        ("l2", "Ridge penalty"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(7.25, 4.6))
    for ax, (parameter, title), label in zip(
        axes.flat[:5], parameters, ("A", "B", "C", "D", "E")
    ):
        current = data[
            data.task.eq("wikimia") & data.parameter.eq(parameter)
        ].copy()
        current["numeric"] = pd.to_numeric(current.value)
        current = current.sort_values("numeric")
        fixed = getattr(FIXED, parameter)
        if parameter == "l2":
            positions = np.arange(len(current))
            ax.plot(
                positions,
                current.auc,
                marker="o",
                color=COLORS["wikimia"],
            )
            ax.set_xticks(positions)
            ax.set_xticklabels(
                [f"{value:g}" for value in current.numeric], fontsize=7
            )
            fixed_position = int(
                np.flatnonzero(np.isclose(current.numeric, fixed))[0]
            )
            ax.axvline(
                fixed_position,
                color=COLORS["second"],
                linestyle="--",
                linewidth=0.8,
            )
        else:
            ax.plot(
                current.numeric,
                current.auc,
                marker="o",
                color=COLORS["wikimia"],
            )
            ax.axvline(
                fixed,
                color=COLORS["second"],
                linestyle="--",
                linewidth=0.8,
            )
        ax.set_title(title)
        ax.set_ylabel("WikiMIA AUC")
        ax.set_ylim(0.89, 0.97)
        ax.grid(axis="y")
        panel_label(ax, label)
    ax = axes.flat[5]
    for task, display in (
        ("wikimia", "WikiMIA"),
        ("aidetect", "AI detection"),
    ):
        current = data[
            data.task.eq(task) & data.parameter.eq("random_seed")
        ].copy()
        current["numeric"] = pd.to_numeric(current.value)
        current = current.sort_values("numeric")
        ax.plot(
            current.numeric,
            current.auc,
            marker="o",
            color=COLORS[task],
            label=display,
        )
    ax.set_title("Random-feature seed")
    ax.set_xlabel("Seed")
    ax.set_ylabel("AUC")
    ax.set_ylim(0.90, 0.99)
    ax.grid(axis="y")
    ax.legend(frameon=False)
    panel_label(ax, "F")
    fig.tight_layout()
    save(fig, "figure_stability", output_dir)
