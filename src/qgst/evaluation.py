"""Evaluate GST checkpoints on the held-out gate sets."""

import torch

from qgst.artifacts import write_benchmark, write_csv, write_json
from qgst.data import CircuitDataset, loader, on_device
from qgst.diagnostics import report_diagnostics
from qgst.metrics import measure
from qgst.physics import physical_parameters
from qgst.runtime import forward_metadata, time_forward, warm_up


def physics_references(test, simulator, device):
    """Score the ideal gate set and the injected gate sets against the test shots."""
    references = {"ideal": {}, "injected": {}}
    for batch in test:
        batch = on_device(batch, device)
        for name, parameters in (("ideal", torch.zeros_like(batch["parameters"])),
                                 ("injected", batch["parameters"])):
            probabilities = simulator.probabilities(simulator.channels(parameters), batch["sequence"])
            for field, values in measure(probabilities, batch["counts"]).items():
                references[name][field] = references[name].get(field, 0.0) + values.sum().item()
    return {name: {key: total / len(test.dataset) for key, total in fields.items()}
            for name, fields in references.items()}


@torch.inference_mode()
def evaluate_variants(run, config, artifact, device, outputs, scenario):
    """Evaluate checkpoints and save predictions and aggregate diagnostics."""
    for variant in config.variants:
        if not (run / variant / "weights.pt").is_file():
            raise FileNotFoundError(run / variant / "weights.pt")
    test = loader(CircuitDataset(artifact, "test", scenario.gate_wires), config)
    simulator = scenario.simulator().to(device)
    warmup = on_device(next(iter(test)), device)
    summary = {}
    for variant in config.variants:
        output = run / variant
        model = scenario.build_model(variant).to(device)
        model.load_state_dict(torch.load(output / "weights.pt", map_location=device, weights_only=True))
        model.eval()
        warm_up(model, warmup)
        elapsed = 0.0
        rows = []
        ptm_size = 4**scenario.qubits
        ptm_sum = torch.zeros((len(scenario.gate_wires), ptm_size, ptm_size), dtype=torch.float64, device=device)
        ideal_ptm_sum = torch.zeros_like(ptm_sum)
        for batch in test:
            batch = on_device(batch, device)
            logits, duration = time_forward(model, batch, device)
            elapsed += duration
            theta = physical_parameters(logits)
            channels = simulator.channels(theta)
            probabilities = simulator.probabilities(channels, batch["sequence"])
            counts = batch["counts"]
            metrics = measure(probabilities, counts)
            observed = counts / counts.sum(dim=1, keepdim=True)
            truth_channels = simulator.channels(batch["parameters"])
            ptm_sum += (channels - truth_channels).abs().sum(dim=0)
            ideal_ptm_sum += (channels - simulator.channels(torch.zeros_like(theta))).abs().sum(dim=0)
            columns = {
                "group_id": batch["group_id"], "circuit_id": batch["circuit_id"],
                "depth": batch["depth"], "observed": observed, "predicted": probabilities,
                "parameters": theta, "truth": batch["parameters"],
                **metrics,
            }
            rows.extend(dict(zip(columns, row, strict=True)) for row in zip(
                *(col.tolist() for col in columns.values()), strict=True
            ))
        summary[variant] = {name: sum(row[name] for row in rows) / len(rows) for name in metrics}
        summary[variant].update({
            "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
            "circuits_per_second": len(rows) / elapsed,
            "test_circuits": len(rows),
        })
        write_json(output / "predictions.json", rows)
        write_json(output / "ptm_error.json", (ptm_sum / len(rows)).tolist())
        write_json(output / "ptm_ideal_drift.json", (ideal_ptm_sum / len(rows)).tolist())
        outputs.extend(output / name for name in ("predictions.json", "ptm_error.json", "ptm_ideal_drift.json"))
        print(f"Evaluated {variant} on {len(rows)} circuits", flush=True)
    references = physics_references(test, simulator, device)
    outputs.extend(write_benchmark(run, {
        **forward_metadata(device, config.batch_size),
        "summary": summary,
        "physics_references": references,
    }))
    diagnostics = run / "diagnostics.json"
    references_csv = run / "physics_references.csv"
    write_json(diagnostics, report_diagnostics(run, artifact, summary, scenario))
    write_csv(references_csv, [{"gate_set": name, **metrics} for name, metrics in references.items()])
    outputs.extend((diagnostics, references_csv))
