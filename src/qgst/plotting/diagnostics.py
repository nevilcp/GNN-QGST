"""Build the experiment figures from saved run data."""

from qgst.artifacts import read_json
from qgst.plotting.benchmarks import plot_scaling
from qgst.plotting.circuits import plot_loss_landscape, plot_ptm, plot_topology
from qgst.plotting.predictions import plot_predictions
from qgst.plotting.training import (
    plot_graph_diagnostics,
    plot_learning_curves,
    plot_trajectories,
)


def plot_diagnostics(run, output, summary, diagnostics, scaling_rows, *, qubits):
    """Render the figures supported by the saved run artifacts."""
    plot_topology(diagnostics["topology"], output, qubits=qubits)
    if diagnostics["loss_landscape"] is not None:
        plot_loss_landscape(diagnostics["loss_landscape"], output)
    histories = {name: read_json(run / name / "history.json") for name in summary}
    plot_learning_curves(histories, output)
    plot_trajectories(histories, diagnostics["validation_parameters"], output)
    if "gnn" in histories:
        plot_graph_diagnostics(histories["gnn"], output)
    plot_predictions(run, output, diagnostics)
    plot_ptm(run, output, diagnostics["injected_ptm_drift"], list(diagnostics["variants"]), qubits=qubits)
    if scaling_rows:
        plot_scaling(scaling_rows, output)
