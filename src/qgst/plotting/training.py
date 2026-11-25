"""Learning curves, physical parameter trajectories, and graph diagnostics."""

from itertools import pairwise

import numpy as np
from matplotlib.ticker import MaxNLocator

from qgst.plotting.style import (
    COLORS,
    LABELS,
    PARAMETER_LABELS,
    WHITEGRID,
    comparison_models,
    plt,
    save,
)


def curriculum_stages(history):
    """Find epochs where the recorded depth limit changes."""
    return [row["epoch"] for prev, row in pairwise(history) if prev["max_depth"] != row["max_depth"]]


def plot_learning_curves(histories, output):
    """Plot validation KL and the L1 penalty over training epochs."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    names = comparison_models(histories)
    gnn = histories.get("gnn", [])
    stages = curriculum_stages(gnn)
    physics_start = next((row["epoch"] for row in gnn if row.get("physics_weight", 0) > 0), None)
    panels = (
        ("kl", "Probabilistic Ground Truth Reconstruction", "Validation KL Divergence"),
        ("l1", "Physical Channel Constraint Enforcement", "Validation Parameter L1 Penalty"),
    )
    for ax, (field, title, ylabel) in zip(axes, panels, strict=True):
        positive = False
        for name in names:
            history = [row for row in histories[name] if field in row["validation"]]
            if history:
                values = np.array([row["validation"][field] for row in history])
                positive |= bool(np.any(values > 0))
                ax.plot([row["epoch"] for row in history], values, color=COLORS[name], linewidth=2,
                        linestyle="--" if name == "transformer" else "-", label=LABELS[name],
                        marker="o" if len(history) == 1 else None)
        if positive:
            ax.set_yscale("log")
        if physics_start is not None:
            ax.axvline(physics_start, color="gray", linestyle=":", label="Physics Loss Active")
        if field == "kl":
            for stage, color, label in zip(stages, ("green", "purple"), ("Medium", "Long"), strict=False):
                ax.axvline(stage, color=color, linestyle=":", label=f"Curriculum Stage ({label})")
        ax.set(title=title, xlabel="Epoch", ylabel=ylabel)
        ax.grid(True, alpha=0.3)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True, min_n_ticks=1))
        if ax.get_legend_handles_labels()[0]:
            ax.legend()
    save(fig, output, "learning_curves", tight=True)


def plot_trajectories(histories, validation_truth, output):
    """Compare validation parameter estimates with the mean injected values."""
    if not {"gnn", "no_curriculum"}.intersection(histories):
        return
    if "gnn" in histories:
        plot_parameter_history(histories["gnn"], validation_truth, (1, 3, 0, 2),
                               (2, 2), (14, 10), ("blue", "green", "orange", "purple"),
                               "Parameter Training Trajectories with Cumulative Curriculum Learning",
                               output, "parameter_trajectories")
        if len(validation_truth) > 4:
            plot_parameter_history(histories["gnn"], validation_truth, (5, 4),
                                   (1, 2), (14, 5), ("blue", "orange"),
                                   "CPHASE Parameter Training Trajectories with Cumulative Curriculum Learning",
                                   output, "cphase_trajectories")
    if "no_curriculum" in histories:
        plot_parameter_history(histories["no_curriculum"], validation_truth, (0, 2),
                               (1, 2), (14, 5), ("red", "red"),
                               "Ablation: Parameter Trajectories without Curriculum Learning",
                               output, "ablation_trajectories", curriculum=False)


def plot_parameter_history(history, truth, indices, shape, size, colors, title, output, name, *, curriculum=True):
    """Plot selected parameters with their injected means and curriculum transitions."""
    fig, axes = plt.subplots(*shape, figsize=size, squeeze=False)
    fig.suptitle(title, fontsize=16)
    epochs = [entry["epoch"] for entry in history]
    parameters = np.array([entry["validation"]["parameters"] for entry in history])
    stages = curriculum_stages(history) if curriculum else []
    for panel, (ax, i, color) in enumerate(zip(axes.flat, indices, colors, strict=True)):
        ax.plot(epochs, parameters[:, i], color=color, linewidth=2 if curriculum else 1.5,
                alpha=1 if curriculum else 0.8, marker="o" if len(epochs) == 1 else None)
        ax.axhline(truth[i], color="red" if curriculum else "black", linestyle="--",
                   label=f"Mean Ground Truth ({truth[i]:.3g})" if curriculum else "Mean Ground Truth")
        for number, (stage, style) in enumerate(zip(stages, (":", "-."), strict=False), start=2):
            ax.axvline(stage, color="gray", linestyle=style,
                       label=f"Curriculum Stage {number}" if panel == 0 else None)
        ax.set(title=f"Predicted {PARAMETER_LABELS[i]}" + ("" if curriculum else " (No Curriculum)"),
               ylabel="Depolarization Amplitude" if i % 2 else "Angle (rad)")
        if panel >= (shape[0] - 1) * shape[1]:
            ax.set_xlabel("Training Epochs")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True, min_n_ticks=1))
        ax.legend()
    save(fig, output, name, tight=True)


@plt.style.context(WHITEGRID)
def plot_graph_diagnostics(history, output):
    """Plot relation weight norms and mean absolute AdaLN modulation."""
    if "relations" in history[-1]:
        # Histories store temporal first and spatial second
        weights = np.asarray(history[-1]["relations"])[:, ::-1]
        fig, ax = plt.subplots(figsize=(6, 5))
        image = ax.pcolormesh(weights, cmap="YlGnBu")
        for (layer, relation), weight in np.ndenumerate(weights):
            rgb = np.array(image.cmap(image.norm(weight))[:3])
            linear_rgb = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
            color = "#262626" if linear_rgb @ [0.2126, 0.7152, 0.0722] > 0.408 else "white"
            ax.text(relation + 0.5, layer + 0.5, f"{weight:.3g}", ha="center", va="center", color=color)
        relation_count = weights.shape[1]
        ax.set(xticks=np.arange(relation_count) + 0.5, xticklabels=["Spatial W", "Temporal W"][-relation_count:],
               yticks=np.arange(len(weights)) + 0.5, xlabel="Relational Channel", ylabel="R-GCN Depth",
               title="Relational Edge Weight Importance Magnitude")
        ax.set_yticklabels([f"Layer {i + 1}" for i in range(len(weights))], rotation=90, va="center")
        ax.invert_yaxis()
        for spine in ax.spines.values():
            spine.set_visible(False)
        fig.colorbar(image, ax=ax).ax.yaxis.set_tick_params(length=6)
        save(fig, output, "graph_diagnostics")

    if "adaln" in history[-1]:
        epochs = [entry["epoch"] for entry in history]
        scale, shift = np.asarray([entry["adaln"] for entry in history]).mean(axis=1).T
        fig, ax = plt.subplots(figsize=(7, 5))
        marker = "o" if len(epochs) == 1 else None
        ax.plot(epochs, shift, color="#6acc64", label=r"$\beta$ (Shift Operator Amplitude)", marker=marker)
        ax.plot(epochs, scale, color="#956cb4", label=r"$\gamma$ (Scale Operator Amplitude)", marker=marker)
        ax.axhline(0, color="black", linewidth=1)
        ax.set(title="AdaLN-Zero Dynamic Weight Activation Over Time", xlabel="Training Epochs",
               ylabel="Mean Absolute Layer Norm Perturbation")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True, min_n_ticks=1))
        ax.legend()
        save(fig, output, "adaln_activation")
