"""Circuit topology, loss surfaces, and process matrix figures."""

from itertools import product

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from qgst.artifacts import read_json
from qgst.plotting.style import GATE_LABELS, LABELS, WHITEGRID, plt, save

SINGLE_GATE_LABELS = ("Padding", "I", "X", "Y")


def plot_topology(graph, output, *, qubits):
    """Draw circuit graph relations with input and measurement nodes for context."""
    fig, ax = plt.subplots(figsize=(10, 6))
    nodes = list(((position + 1, 1 - wire) for position, wire in zip(graph["position"], graph["wire"], strict=True)))
    inputs = [(0, 1 - wire) for wire in range(qubits)]
    sink = (graph["depth"] + 1, 1 if qubits == 1 else 0.5)
    edge_colors = ("black", "purple", "red")

    def edge(source, target, relation):
        ax.annotate("", xy=target, xytext=source, arrowprops={
            "arrowstyle": "<->" if relation == 1 else "-|>", "color": edge_colors[relation],
            "linewidth": 2, "mutation_scale": 20, "shrinkA": 22, "shrinkB": 22,
        })

    for (source, target), relation in zip(graph["edges"], graph["relations"], strict=True):
        if relation == 0 or source < target:
            edge(nodes[source], nodes[target], relation)
    for wire, start in enumerate(inputs):
        wire_nodes = [point for point, node_wire in zip(nodes, graph["wire"], strict=True)
                      if node_wire == wire]
        if wire_nodes:
            edge(start, wire_nodes[0], 0)
            edge(wire_nodes[-1], sink, 2)
        else:
            edge(start, sink, 2)

    positions = inputs + nodes + [sink]
    gate_labels = SINGLE_GATE_LABELS if qubits == 1 else GATE_LABELS
    labels = [f"Q{wire}" for wire in range(qubits)] + [
        f"{gate_labels[gate]}_t{int(depth)}"
        for gate, (depth, _) in zip(graph["gate"], nodes, strict=True)
    ] + ["M_sink"]
    colors = ["lightblue"] * qubits + ["lightgreen"] * len(nodes) + ["salmon"]
    ax.scatter(*zip(*positions, strict=True), s=2000, c=colors, edgecolors="black", zorder=3)
    for (depth, wire), label in zip(positions, labels, strict=True):
        ax.text(depth, wire, label, ha="center", va="center", weight="bold", zorder=4)
    relations = (("purple", "Spatial Edge (Qubit Entanglement)"),
                 ("black", "Temporal Edge (Time Decoding)"), ("red", "Measurement Funnel Edge"))
    if qubits == 1:
        relations = relations[1:]
    ax.legend(handles=[Line2D([], [], color=color, linewidth=2, label=label)
                       for color, label in relations], loc="upper right")
    ax.set(xlim=(-0.35, graph["depth"] + 1.35), ylim=(-0.13, 1.32) if qubits == 2 else (0.65, 1.35))
    title = "Single-Qubit Circuit Graph" if qubits == 1 else "Heterogeneous Spatial-Temporal Graph Encoding of Quantum Circuits"
    ax.set_title(title, fontsize=14)
    ax.axis("off")
    save(fig, output, "circuit_topology", tight=True)


@plt.style.context(WHITEGRID)
def plot_loss_landscape(landscape, output):
    """Plot the saved controlled-phase error surface."""
    angle_grid, rate_grid = np.meshgrid(landscape["angles"], landscape["rates"])
    surface = np.asarray(landscape["mse"])
    fig, ax = plt.subplots(figsize=(8, 6), subplot_kw={"projection": "3d"})
    image = ax.plot_surface(angle_grid, rate_grid, surface * 1e4,
                            cmap="viridis", edgecolor="none", alpha=0.9)
    ax.set(xlabel=r"$\theta_{err}$ Over-rotation (rad)", ylabel=r"$\lambda_{depol}$ Depolarization",
           zlabel=r"Probability MSE ($10^{-4}$)", title="CPHASE QGST Optimization Landscape")
    ax.yaxis.labelpad = 12
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_major_locator(MaxNLocator(4))
    fig.colorbar(image, ax=ax, shrink=0.5, aspect=5, pad=0.12)
    save(fig, output, "cphase_loss_landscape")


def plot_ptm(run, output, injected_drift, names, *, qubits):
    """Compare held-out Pauli transfer matrices with ideal and injected gate sets."""
    ideal_panel = ("Ideal vs Injected Ground Truth", np.asarray(injected_drift), "Reds")
    for index, name in enumerate(names):
        predicted = np.asarray(read_json(run / name / "ptm_error.json"))
        prediction_panel = (f"{LABELS[name]} Prediction vs Injected Ground Truth", predicted, "Blues")
        filename = "ptm_error" if index == 0 else f"ptm_error_{name}"
        plot_ptm_panels((ideal_panel, prediction_panel), output, filename,
                        "Pauli Transfer Matrix (PTM) Evaluation Validations", qubits=qubits)

    if all((run / name / "ptm_ideal_drift.json").is_file() for name in names):
        predictions = [(f"{LABELS[name]} Prediction vs Ideal",
                        np.asarray(read_json(run / name / "ptm_ideal_drift.json")), "Reds") for name in names]
        plot_ptm_panels(predictions, output, "ptm_ideal_drift", "Mean Absolute PTM Drift from Ideal Gates", qubits=qubits)


def plot_ptm_panels(comparisons, output, filename, title, *, qubits):
    """Render entrywise transfer-matrix differences with scales shared within each comparison."""
    gate_labels = SINGLE_GATE_LABELS if qubits == 1 else GATE_LABELS
    gate_count = len(gate_labels) - 1
    fig, axes = plt.subplots(gate_count, len(comparisons),
                            figsize=(6 * len(comparisons), 4 * gate_count), squeeze=False)
    fig.suptitle(title, fontsize=16)
    paulis = ["".join(terms) for terms in product("IXYZ", repeat=qubits)]
    for column, (label, entries, cmap) in enumerate(comparisons):
        vmax = entries[1:].max() or 1
        for gate, ax in enumerate(axes[:, column], start=1):
            image = ax.imshow(entries[gate], cmap=cmap, vmin=0, vmax=vmax, interpolation="nearest")
            ax.set_title(f"{label}\n{gate_labels[gate]}")
            ticks = np.arange(len(paulis))
            ax.set_xticks(ticks, paulis, rotation=90, fontsize=8)
            ax.set_yticks(ticks, paulis, fontsize=8)
            fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    save(fig, output, filename, tight=True)
