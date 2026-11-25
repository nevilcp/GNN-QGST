"""Model benchmarks, ablations, and scaling figures."""

import numpy as np

from qgst.plotting.style import (
    ABLATIONS,
    COLORS,
    LABELS,
    MODELS,
    MUTED,
    WHITEGRID,
    comparison_models,
    plt,
    save,
)


def plot_benchmarks(output, summary):
    """Plot model comparisons from recorded scores."""
    names = comparison_models(summary)
    fields = ("kl", "mse", "nll_per_shot", "tvd")
    labels = ("KL Divergence", "Prob MSE", "Negative log L", "TVD")
    x = np.arange(len(fields))
    width = 0.7 / len(names)
    fig, ax = plt.subplots(figsize=(10, 6))
    for index, name in enumerate(names):
        offset = (index - (len(names) - 1) / 2) * width
        label = {"gnn": "GNN Graph", "transformer": "Transformer Seq"}.get(name, LABELS[name])
        scores = [summary[name][field] for field in fields]
        bars = ax.bar(x + offset, scores, width, label=label, color=COLORS[name])
        ax.bar_label(bars, labels=[f"{score:.4f}" for score in scores], padding=3)
    ax.set(xticks=x, xticklabels=labels, ylabel="Score", title="Evaluation Metrics Comparison: GNN vs Transformer"
           if all(name in names for name in MODELS) else "Evaluation Metrics Comparison")
    ax.margins(y=0.09)
    ax.legend()
    save(fig, output, "benchmarks", tight=True)

    ablations = [name for name in ABLATIONS if name in summary]
    if len(ablations) > 1:
        plot_ablation_benchmark(ablations, summary, output)


@plt.style.context(WHITEGRID)
def plot_ablation_benchmark(names, summary, output):
    """Compare held-out KL divergence across graph ablations."""
    fig, ax = plt.subplots(figsize=(8, 5))
    scores = [summary[name]["kl"] for name in names]
    bars = ax.bar(["Full GNN" if name == "gnn" else LABELS[name] for name in names],
                  scores, color=[COLORS[name] for name in names])
    ax.bar_label(bars, labels=[f"{score:.2g}" for score in scores], padding=4)
    ax.set(title="Structural Architectural Ablation Study Benchmark", ylabel="Final Kullback-Leibler Divergence")
    ax.margins(y=0.1)
    save(fig, output, "ablation_benchmark")


@plt.style.context(WHITEGRID)
def plot_scaling(rows, output):
    """Plot measured parameter counts and throughput by qubit count."""
    fields = (
        ("trainable_parameters", "Trainable Parameters (Log Scale)",
         "Network Parameter Count vs Quantum Processor Scaling", "network_scaling", "log"),
        ("circuits_per_second", "Inference Throughput (Circuits / sec)",
         "Batched Inference Throughput Over Qubit Lattice Growth", "inference_throughput", "linear"),
    )
    for metric, ylabel, title, filename, scale in fields:
        fig, ax = plt.subplots(figsize=(7, 5))
        for name in ("transformer", "gnn"):
            entries = sorted((row for row in rows if row["variant"] == name), key=lambda row: row["qubits"])
            if entries:
                ax.plot([entry["qubits"] for entry in entries], [entry[metric] for entry in entries],
                        color=MUTED[name], marker="s" if name == "gnn" else "o",
                        linestyle="-" if name == "gnn" else "--",
                        label="Advanced R-GCN Graph" if name == "gnn" else "Transformer Sequence")
        ax.set(xlabel=r"Number of Physical Qubits ($N$)", ylabel=ylabel, title=title, yscale=scale,
               xticks=sorted({row["qubits"] for row in rows}))
        ax.legend(loc="upper left" if scale == "log" else "upper right")
        save(fig, output, filename)
