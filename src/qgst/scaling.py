"""Measure network forward passes as circuit and readout dimensions grow."""

from statistics import median

import numpy as np
import torch

from qgst.artifacts import write_csv, write_json
from qgst.data import circuit_graph, collate, on_device
from qgst.models import build_model
from qgst.runtime import forward_metadata, time_forward, warm_up


def probe_batch(wires, depth, batch_size, rng, gate_wires, parameter_count):
    """Build a synthetic batch with line connectivity and a full computational-basis readout."""
    rows = []
    for idx in range(batch_size):
        circuit = rng.integers(len(gate_wires), size=depth).tolist()
        counts = rng.integers(1, 100, size=2**wires).tolist()
        rows.append((circuit, circuit_graph(circuit, gate_wires), counts, counts, [0.0] * parameter_count, 0, idx))
    return collate(rows)


@torch.inference_mode()
def benchmark_scaling(run, config, device, outputs, scenario):
    """Measure warmed-up neural forward passes on device-resident synthetic batches."""
    rng = np.random.default_rng(config.seed)
    torch.manual_seed(config.seed)
    native_batch = min(32, config.batch_size)
    samples, repeats = 5, 10
    rows = []
    widths = (1, 2, 4, 6, 8, 10) if scenario.qubits == 1 else (2, 4, 6, 8, 10)
    for wires in widths:
        depth = max(1, config.max_depth * wires // 2)
        probe_rng = rng
        if wires == 1:
            gate_wires, parameters = scenario.gate_wires, scenario.parameter_count
            probe_rng = np.random.default_rng(config.seed)
        else:
            # The two-wire probe uses the same vocabulary as the two-qubit experiment
            gate_wires = [tuple(range(wires))]
            gate_wires += [(wire,) for wire in range(wires) for _ in range(2)]
            gate_wires += [(wire, wire + 1) for wire in range(wires - 1)]
            parameters = 6
        batch = probe_batch(wires, depth, native_batch, probe_rng, gate_wires, parameters)
        batch = on_device(batch, device)
        for variant in ("gnn", "transformer"):
            model = build_model(variant, wires=wires, tokens=len(gate_wires), max_depth=depth,
                                parameters=parameters).to(device).eval()
            warm_up(model, batch)
            timings = [time_forward(model, batch, device, repeats=repeats)[1] for _ in range(samples)]
            rows.append({
                "variant": variant, "qubits": wires, "gate_operations": depth,
                "graph_nodes": batch["graph"].num_nodes / native_batch,
                "graph_edges": batch["graph"].num_edges / native_batch,
                "outcomes": 2**wires,
                "trainable_parameters": sum(parameter.numel() for parameter in model.parameters()),
                "circuits_per_second": native_batch * repeats / median(timings),
            })
    write_json(run / "scaling.json", {
        **forward_metadata(device, native_batch),
        "timing_samples": samples, "repeats_per_sample": repeats,
        "rows": rows,
    })
    write_csv(run / "scaling.csv", rows)
    outputs.extend((run / "scaling.json", run / "scaling.csv"))
