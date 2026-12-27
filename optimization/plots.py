"""Charts for cross-validation, Optuna, and held-out comparisons."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

METRIC_NAMES = ["accuracy", "precision", "recall", "f1", "roc_auc"]
METRIC_LABELS = ["Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC"]


def _style():
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.grid": True,
            "grid.alpha": 0.25,
            "font.size": 11,
        }
    )


def plot_grouped_metrics(rows: list[dict], path: Path, title: str) -> None:
    _style()
    models = [row["model"] for row in rows]
    x = np.arange(len(METRIC_NAMES))
    width = 0.8 / max(len(models), 1)
    fig, ax = plt.subplots(figsize=(11, 5.5))
    for index, row in enumerate(rows):
        offset = (index - (len(models) - 1) / 2) * width
        values = [row[name] for name in METRIC_NAMES]
        ax.bar(x + offset, values, width=width, label=row["model"])
    ax.set_xticks(x, METRIC_LABELS)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Score")
    ax.set_title(title)
    # Below the chart, so the legend never covers the bars.
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.07), ncol=4, fontsize=9)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140)
    plt.close(fig)


def plot_cv_errorbars(rows: list[dict], path: Path, title: str) -> None:
    """rows contain metric -> {mean, std} plus a model name."""
    _style()
    models = [row["model"] for row in rows]
    x = np.arange(len(METRIC_NAMES))
    width = 0.8 / max(len(models), 1)
    fig, ax = plt.subplots(figsize=(11, 5.5))
    for index, row in enumerate(rows):
        offset = (index - (len(models) - 1) / 2) * width
        means = [row[name]["mean"] for name in METRIC_NAMES]
        stds = [row[name]["std"] for name in METRIC_NAMES]
        ax.bar(x + offset, means, width=width, yerr=stds, capsize=3, label=row["model"])
    ax.set_xticks(x, METRIC_LABELS)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Mean ± standard deviation")
    ax.set_title(title)
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140)
    plt.close(fig)


def plot_confusion(matrix: list[list[int]], path: Path, title: str) -> None:
    _style()
    fig, ax = plt.subplots(figsize=(5, 4))
    values = np.asarray(matrix, dtype=float)
    image = ax.imshow(values, cmap="Blues")
    ax.set_xticks([0, 1], ["Control", "ADHD"])
    ax.set_yticks([0, 1], ["Control", "ADHD"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(title)
    for row in range(2):
        for col in range(2):
            ax.text(col, row, int(values[row, col]), ha="center", va="center", color="black")
    fig.colorbar(image, ax=ax, fraction=0.046)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140)
    plt.close(fig)


def plot_optuna_history(history, path: Path, title: str) -> None:
    _style()
    col = "value" if "value" in history.columns else "value_f1"
    completed = history.dropna(subset=[col]).sort_values("trial")
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(completed["trial"], completed[col], marker="o", label="Trial score")
    if len(completed):
        ax.plot(completed["trial"], completed[col].cummax(), label="Best so far")
    ax.set_xlabel("Trial")
    ax.set_ylabel("Mean CV / validation objective")
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140)
    plt.close(fig)


def plot_before_after(before: dict, after: dict, path: Path, title: str) -> None:
    rows = [
        {"model": "Before feedback", **before},
        {"model": "After approved feedback", **after},
    ]
    plot_grouped_metrics(rows, path, title)
