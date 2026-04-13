"""Visualization utilities for transition matrices and advantage heatmaps."""

from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.colors import TwoSlopeNorm
from matplotlib.ticker import FuncFormatter

if TYPE_CHECKING:
    from mr_align.advantage import Advantage


def plot_transition_matrices(advantage: Advantage, out_dir: str) -> None:
    """Plot positive, negative, and global raw transition matrices as heatmaps."""
    os.makedirs(out_dir, exist_ok=True)
    state_names = list(advantage.state_to_index.keys())

    w_positive = advantage.positive_space.transfer_matrix_with_em
    w_negative = advantage.negative_space.transfer_matrix_with_em
    w_global = advantage.global_space.transfer_matrix_with_em

    for matrix, title, fname in [
        (w_positive, "Positive transition matrix", "pos_w.png"),
        (w_negative, "Negative transition matrix", "neg_w.png"),
        (w_global, "Global transition matrix", "global_w.png"),
    ]:
        plt.figure(figsize=(12, 10))
        sns.heatmap(
            matrix,
            xticklabels=state_names,
            yticklabels=state_names,
            cmap="coolwarm",
            annot=False,
            cbar=True,
        )
        plt.title(title)
        plt.xlabel("To State")
        plt.ylabel("From State")
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, fname))
        plt.close()


def _outline_extremes(
    ax,
    M: np.ndarray,
    low_q: float = 15.0,
    high_q: float = 85.0,
    lw: float = 1.8,
    color: str = "black",
) -> None:
    low_thr = np.nanpercentile(M, low_q)
    high_thr = np.nanpercentile(M, high_q)

    for threshold, comparison in [(low_thr, "le"), (high_thr, "ge")]:
        if comparison == "le":
            Il, Jl = np.where(M <= threshold)
        else:
            Il, Jl = np.where(M >= threshold)
        for i, j in zip(Il, Jl):
            ax.add_patch(
                plt.Rectangle(
                    (j, i), 1, 1,
                    fill=False,
                    facecolor="none",
                    edgecolor=color,
                    linewidth=lw,
                    zorder=5,
                    clip_on=True,
                )
            )


def plot_advantage_heatmap(advantage: Advantage, out_dir: str) -> None:
    """Plot academic-style dual-panel advantage heatmap (paper figure)."""
    os.makedirs(out_dir, exist_ok=True)

    w_positive = advantage.compute_advantage(True, log=False, em=True)
    w_negative = advantage.compute_advantage(False, log=False, em=True)
    state_names = list(advantage.state_to_index.keys())

    M_pos = np.asarray(w_positive)[:-1, 1:]
    M_neg = np.asarray(w_negative)[:-1, 1:]

    x_labels = list(state_names)[1:]
    y_labels = list(state_names)[:-1]

    sns.set_theme(style="white")
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": [
            "Times New Roman", "Nimbus Roman", "TeX Gyre Termes",
            "STIXGeneral", "DejaVu Serif", "CMU Serif",
        ],
        "mathtext.fontset": "stix",
        "axes.unicode_minus": False,
        "font.size": 9.5,
        "axes.titlesize": 12,
        "axes.labelsize": 10,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
    })

    V_MIN, V_CENTER, V_MAX = np.exp(-1.0), 1.0, np.exp(1.0)
    norm = TwoSlopeNorm(vmin=V_MIN, vcenter=V_CENTER, vmax=V_MAX)
    cmap = sns.diverging_palette(210, 10, s=58, l=56, as_cmap=True)

    fig = plt.figure(figsize=(8.2, 3.2))
    gs = fig.add_gridspec(nrows=1, ncols=3, width_ratios=[1, 1, 0.045], wspace=0.18)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    cax = fig.add_subplot(gs[0, 2])

    def _draw_heat(ax, M, title, show_ylabel=True):
        hm = sns.heatmap(
            M, ax=ax, cmap=cmap, norm=norm,
            xticklabels=x_labels,
            yticklabels=y_labels if show_ylabel else False,
            cbar=False, linewidths=0.2, linecolor="white", square=True,
        )
        ax.set_title(title, pad=4)
        ax.set_xlabel("To State")
        ax.set_ylabel("From State" if show_ylabel else "")
        ax.tick_params(axis="x", bottom=True, labelbottom=True, top=False)
        plt.setp(ax.get_xticklabels(), rotation=40, ha="right", rotation_mode="anchor")
        if show_ylabel:
            ax.tick_params(axis="y", which="both", left=True, labelleft=True)
            ax.yaxis.set_ticks_position("left")
            ax.yaxis.set_label_position("left")
            for t in ax.get_yticklabels():
                t.set_rotation(0)
                t.set_color("black")
        else:
            ax.tick_params(axis="y", which="both", left=False, labelleft=False)
        return hm

    _draw_heat(ax1, M_pos, "Positive transition advantage", show_ylabel=True)
    hm2 = _draw_heat(ax2, M_neg, "Negative transition advantage", show_ylabel=False)

    cb = fig.colorbar(hm2.collections[0], cax=cax)
    cb.set_label("Advantage Scope")
    cb.ax.tick_params(labelsize=8)
    cb.outline.set_visible(False)
    for spine in cb.ax.spines.values():
        spine.set_visible(False)
    cb.ax.set_frame_on(False)

    _outline_extremes(ax1, M_pos)
    _outline_extremes(ax2, M_neg)

    fig.subplots_adjust(left=0.23, right=0.985, top=0.92, bottom=0.16)

    out_path = os.path.join(out_dir, "final_transition_advantage.png")
    plt.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)


def plot_delta_scores(data: dict, out_prefix: str, out_dir: str) -> tuple[Path, Path]:
    """Plot delta-score bar chart comparing base vs MR-ALIGN results.

    Args:
        data: Nested dict ``data[model][dataset][metric] = (base_score, mr_score)``
        out_prefix: Output filename prefix (without extension)
        out_dir: Output directory
    """
    plt.rcParams.update({
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "font.size": 8,
        "axes.titlesize": 9,
        "axes.labelsize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.family": "serif",
        "font.serif": [
            "Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif",
        ],
    })

    models = list(data.keys())
    datasets = list(data[models[0]].keys())
    metrics = list(data[models[0]][datasets[0]].keys())
    metric_xticklabels = [m.replace(" ", "\n") for m in metrics]

    fill_colors = ["#A6CEE3", "#B2DF8A", "#FDBF6F"]

    all_deltas_pct = []
    for model in models:
        for ds in datasets:
            for m in metrics:
                base, mr = data[model][ds][m]
                all_deltas_pct.append((mr - base) * 100.0)

    y_min = -5.0
    max_pos = max(all_deltas_pct) if all_deltas_pct else 0.0
    y_max = max(5.0, max_pos * 1.20)
    y_max = float(np.ceil(y_max))

    fig, axes = plt.subplots(
        len(models), len(datasets), figsize=(5.6, 4.10), sharey=True,
    )
    fig.subplots_adjust(
        left=0.105, right=0.995, top=0.90, bottom=0.16,
        wspace=0.12, hspace=0.42,
    )

    x = np.arange(len(metrics))
    bar_w = 0.52

    for r, model in enumerate(models):
        for c, ds in enumerate(datasets):
            ax = axes[r, c] if len(models) > 1 else axes[c]
            deltas_pct = np.array(
                [(data[model][ds][m][1] - data[model][ds][m][0]) * 100.0 for m in metrics],
                dtype=float,
            )
            for i in range(len(metrics)):
                ax.bar(
                    x[i], deltas_pct[i], width=bar_w,
                    color=fill_colors[i % len(fill_colors)],
                    edgecolor="black", linewidth=0.7,
                )
                pad = (y_max - y_min) * 0.03
                va = "bottom" if deltas_pct[i] >= 0 else "top"
                y_pos = deltas_pct[i] + pad if deltas_pct[i] >= 0 else deltas_pct[i] - pad
                ax.text(x[i], y_pos, f"{deltas_pct[i]:+0.1f}%", ha="center", va=va)

            ax.axhline(0.0, linewidth=0.9)
            ax.grid(axis="y", linestyle=":", linewidth=0.6)
            if r == 0:
                ax.set_title(ds)
            ax.set_xticks(x)
            ax.set_xticklabels(metric_xticklabels)
            ax.set_ylim(y_min, y_max)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

    for r in range(len(models)):
        row_ax = axes[r, 0] if len(models) > 1 else axes[0]
        row_ax.set_ylabel("Δ Score")
        row_ax.yaxis.set_major_formatter(FuncFormatter(lambda v, pos: f"{v:.0f}%"))
        row_ax.text(
            -0.35, 0.5, models[r], transform=row_ax.transAxes,
            rotation=90, va="center", ha="center", fontsize=9,
        )

    out_dir_path = Path(out_dir)
    out_dir_path.mkdir(parents=True, exist_ok=True)
    pdf_path = out_dir_path / f"{out_prefix}.pdf"
    png_path = out_dir_path / f"{out_prefix}.png"
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, bbox_inches="tight")
    plt.close(fig)
    return pdf_path, png_path
