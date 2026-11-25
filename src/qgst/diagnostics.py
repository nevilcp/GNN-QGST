"""Compute reproducible numerical inputs for the GST figures."""

import numpy as np
import torch

from qgst.artifacts import read_json
from qgst.config import comparison_models
from qgst.data import circuit_graph


def probability_density(grid, observations, bandwidth=0.01):
    """Estimate a density on [0, 1] with reflected Gaussian kernels."""
    # A fixed bandwidth keeps the estimate defined for deterministic outcomes
    values, counts = np.unique(observations, return_counts=True)
    density = np.zeros_like(grid)
    for sample in (values, -values, 2 - values):
        distance = (grid[:, None] - sample) / bandwidth
        density += np.exp(-0.5 * distance**2) @ counts
    return density / (counts.sum() * bandwidth * np.sqrt(2 * np.pi))


def _loss_landscape(artifact, indices, simulator):
    """Sweep controlled-phase noise with local gate parameters fixed to the injected values."""
    group = artifact["groups"][artifact["split"]["test"][0]]
    truth = torch.tensor(group["parameters"], dtype=torch.float64)
    angles = torch.linspace(-0.05, 0.05, 50, dtype=torch.float64)
    rates = torch.linspace(0.0001, 0.01, 50, dtype=torch.float64)
    angle_grid, rate_grid = torch.meshgrid(angles, rates, indexing="xy")
    parameters = truth.expand(angle_grid.numel(), -1).clone()
    parameters[:, 4] = angle_grid.flatten()
    parameters[:, 5] = rate_grid.flatten()
    channels = simulator.channels(parameters)
    loss = torch.zeros_like(parameters[:, 4])
    for index in indices:
        counts = torch.tensor(group["targets"][index], dtype=torch.float64)
        sequence = torch.tensor(artifact["circuits"][index]).expand(len(parameters), -1)
        error = simulator.probabilities(channels, sequence) - counts / counts.sum()
        loss += error.square().mean(dim=1)
    surface = (loss / len(indices)).reshape_as(angle_grid)
    return {
        "angles": angles.tolist(), "rates": rates.tolist(), "mse": surface.tolist(),
        "group_id": artifact["split"]["test"][0], "circuit_ids": indices,
    }


def _prediction_diagnostics(rows, final_gate, grid):
    observed = np.asarray([row["observed"] for row in rows])
    predicted = np.clip(np.asarray([row["predicted"] for row in rows]), 0, 1)
    categories = final_gate[[row["circuit_id"] for row in rows]]
    residuals = {label: (observed[mask] - predicted[mask]).ravel().tolist()
                 for i, label in enumerate(("X", "Y", "CPHASE"), start=1) if (mask := categories == i).any()}
    parameter_errors = (np.asarray([row["parameters"] for row in rows])
                        - np.asarray([row["truth"] for row in rows]))
    by_depth = {}
    for row in rows:
        by_depth.setdefault(row["depth"], []).append(row["tvd"])
    return {
        "observed_density": probability_density(grid, observed.ravel()).tolist(),
        "predicted_density": probability_density(grid, predicted.ravel()).tolist(),
        "probability_residuals": residuals,
        "parameter_residuals": parameter_errors.T.tolist(),
        "tvd_by_depth": [[depth, np.mean(values), np.std(values) / np.sqrt(len(values))]
                         for depth, values in sorted(by_depth.items())],
    }


@torch.inference_mode()
def report_diagnostics(run, artifact, variants, scenario):
    """Build report data from the run's circuit design and recorded predictions."""
    circuits = artifact["circuits"]
    entangling = sorted((i for i, circuit in enumerate(circuits) if scenario.qubits == 2 and 5 in circuit),
                        key=lambda index: len(circuits[index]))
    # Prefer two local gates on opposite wires feeding one entangling gate
    examples = (circuits[i] for i in entangling if len(circuits[i]) == 3)
    wires = scenario.gate_wires
    fallback = circuits[entangling[0]] if entangling else circuits[0]
    if scenario.qubits == 1:
        fallback = min(circuits, key=lambda circuit: abs(len(circuit) - 3))
    example = next((c for c in examples if c[-1] == 5 and len(wires[c[0]]) == len(wires[c[1]]) == 1
                    and wires[c[0]] != wires[c[1]]), fallback)
    graph = circuit_graph(example, wires)
    simulator = scenario.simulator()
    truth = torch.tensor([artifact["groups"][i]["parameters"] for i in artifact["split"]["test"]],
                         dtype=torch.float64)
    ideal = simulator.channels(torch.zeros_like(truth[:1]))
    landscape = None
    if entangling:
        sample = np.linspace(0, len(entangling) - 1, min(12, len(entangling)), dtype=int)
        landscape = _loss_landscape(artifact, [entangling[i] for i in sample], simulator)
    gate_family = (0, 0, 1, 2) if scenario.qubits == 1 else (0, 1, 2, 1, 2, 3)
    final_gate = np.asarray([next((gate_family[gate] for gate in reversed(circuit) if gate), 0)
                             for circuit in circuits])
    grid = np.linspace(0, 1, 301)
    return {
        "schema": 1,
        "topology": {"depth": len(example), "gate": graph.gate.tolist(), "wire": graph.wire.tolist(),
                     "position": graph.position.tolist(), "edges": graph.edge_index.T.tolist(),
                     "relations": graph.edge_type.tolist()},
        "loss_landscape": landscape,
        "injected_ptm_drift": (simulator.channels(truth) - ideal).abs().mean(dim=0).tolist(),
        "validation_parameters": np.mean(
            [artifact["groups"][i]["parameters"] for i in artifact["split"]["validation"]], axis=0
        ).tolist(),
        "probability_grid": grid.tolist(),
        "variants": {name: _prediction_diagnostics(read_json(run / name / "predictions.json"), final_gate, grid)
                     for name in comparison_models(variants)},
    }
