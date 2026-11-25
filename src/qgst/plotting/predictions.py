"""Probability, residual, and circuit depth diagnostics."""

import numpy as np
from matplotlib.colors import to_rgba
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator

from qgst.artifacts import read_json
from qgst.plotting.style import (
    COLORS,
    LABELS,
    MODELS,
    MUTED,
    PARAMETER_LABELS,
    WHITEGRID,
    plt,
    save,
)


@plt.style.context(WHITEGRID)
def plot_predictions(run, output, diagnostics):
    """Render calibration, density, residual, and depth plots from saved predictions."""
    variants = diagnostics["variants"]
    comparison = list(variants)
    predictions = {name: read_json(run / name / "predictions.json") for name in comparison}
    observed = {name: np.asarray([row["observed"] for row in predictions[name]]) for name in comparison}
    predicted = {name: np.clip(np.asarray([row["predicted"] for row in predictions[name]]), 0, 1)
                 for name in comparison}
    grid = diagnostics["probability_grid"]
    fig, ax = plt.subplots(figsize=(7, 5))
    empirical, = ax.plot(grid, variants[comparison[0]]["observed_density"],
                         color="black", linestyle="--", linewidth=2, label="Empirical Target")
    handles = [empirical]
    for name in comparison:
        density = variants[name]["predicted_density"]
        ax.fill_between(grid, density, color=COLORS[name], alpha=0.2, linewidth=0)
        ax.plot(grid, density, color=COLORS[name], linewidth=1)
        handles.append(Patch(facecolor=to_rgba(COLORS[name], 0.2),
                             edgecolor=COLORS[name], label=f"{LABELS[name]} Reconstruction"))
    ax.set(xlim=(0, 1), ylim=(0, None), xlabel="Measurement Probability Amplitude", ylabel="Density",
           title=r"Kernel Density Estimation of Global $P_{obs}$ Probabilities")
    ax.legend(handles=handles)
    save(fig, output, "probability_kde")

    fig, ax = plt.subplots(figsize=(7, 5))
    for name in reversed(comparison):
        ax.scatter(observed[name].ravel(), predicted[name].ravel(), color=COLORS[name],
                   alpha=0.6 if name == "gnn" else 0.4, s=15, label=f"{LABELS[name]} Scatter")
    ax.plot([0, 1], [0, 1], "k--", linewidth=2, label="Perfect Calibration Boundary")
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel=r"Observed Ground Truth $P_{obs}$", ylabel=r"Simulated $P_{sim}$",
           title="Empirical vs Model Predicted Expectation Values")
    ax.legend(loc="upper left")
    save(fig, output, "probability_diagnostics")

    plot_residuals(output, variants)
    plot_tvd(output, variants)


def residual_boxes(ax, data, labels, colors):
    """Draw comparable residual distributions against a zero-error reference."""
    boxes = ax.boxplot(data, patch_artist=True)
    for patch, color in zip(boxes["boxes"], colors, strict=True):
        patch.set(facecolor=color, alpha=0.6)
    ax.set_xticks(range(1, len(labels) + 1), labels)
    ax.axhline(0, color="black", linestyle="--", alpha=0.5)


def plot_residuals(output, variants):
    """Compare probability errors by last nonidentity gate and physical errors by parameter."""
    names = list(variants)
    data, labels, colors = [], [], []
    for label in ("X", "Y", "CPHASE"):
        for name in names:
            residuals = variants[name]["probability_residuals"]
            if label in residuals:
                data.append(residuals[label])
                labels.append(f"{'TF' if name == 'transformer' else LABELS[name]} {label}")
                colors.append(COLORS[name])
    if data:
        fig, ax = plt.subplots(figsize=(8, 5))
        residual_boxes(ax, data, labels, colors)
        ax.set(title="Probability Residual Distribution by Final Gate",
               ylabel=r"Residual Error ($P_{obs} - P_{sim}$)")
        if any(name not in MODELS for name in names):
            ax.tick_params(axis="x", labelrotation=25)
        save(fig, output, "probability_residuals")

    columns = len(variants[names[0]]["parameter_residuals"]) // 2
    fig, axes = plt.subplots(2, columns, figsize=(4 * columns, 6))
    for i, ax in enumerate(axes.flat):
        residual_boxes(ax, [variants[name]["parameter_residuals"][i] for name in names],
                       [LABELS[name] for name in names],
                       [COLORS[name] for name in names])
        ax.set_title(PARAMETER_LABELS[i])
        if any(name not in MODELS for name in names):
            ax.tick_params(axis="x", labelrotation=25)
    save(fig, output, "parameter_residuals", tight=True)


def plot_tvd(output, variants):
    """Plot mean TVD by depth with a one-standard-error band for the main models."""
    fig, ax = plt.subplots(figsize=(7, 5))
    for name, data in variants.items():
        depths, means, errors = np.asarray(data["tvd_by_depth"]).T
        ax.plot(depths, means, color=MUTED[name], label=f"{LABELS[name]} TVD",
                linestyle="--" if name == "no_curriculum" else "-",
                marker="o" if len(depths) == 1 else None)
        if name in MODELS:
            ax.fill_between(depths, np.clip(means - errors, 0, 1), np.clip(means + errors, 0, 1),
                            color=COLORS[name], alpha=0.1)
    ax.set(xlabel="Circuit Operational Depth", ylabel="Total Variation Distance",
           title="Total Variation Distance (TVD) over Sequence Depth")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.legend(loc="upper left")
    save(fig, output, "tvd_vs_depth")
