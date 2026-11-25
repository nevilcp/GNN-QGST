import math
from itertools import chain

import torch

from qgst.config import Config
from qgst.data import CircuitDataset, loader
from qgst.models import build_model
from qgst.single_qubit.data import GATE_IDS, generate, parse_pygsti
from qgst.single_qubit.physics import WIRES, ProbabilitySimulator


def test_single_qubit_generates_reproducible_disjoint_shot_samples():
    config = Config(seed=42, noise_draws=5, circuits=12, max_depth=4, shots=100, epochs=1, batch_size=8,
                    learning_rate=0.001, weight_decay=0.0001, physics_weight=0.001, variants=["gnn", "transformer"])
    artifact = generate(config)
    assert artifact == generate(config)
    assert artifact["schema"] == 1
    assert len({tuple(circuit) for circuit in artifact["circuits"]}) == config.circuits
    assert all(1 <= len(circuit) <= config.max_depth for circuit in artifact["circuits"])
    assert sorted(chain.from_iterable(artifact["split"].values())) == list(range(config.noise_draws))
    for group in artifact["groups"]:
        assert len(group["parameters"]) == 4
        assert len(group["inputs"]) == len(group["targets"]) == config.circuits
        assert all(len(row) == 2 and sum(row) == config.shots for row in group["inputs"] + group["targets"])
    assert any(group["inputs"] != group["targets"] for group in artifact["groups"])

    test = CircuitDataset(artifact, "test", WIRES)
    batch = next(iter(loader(test, config)))
    assert batch["counts"].shape == batch["inputs"].shape == (config.batch_size, 2)
    assert (batch["graph"].edge_type == 0).all()
    torch.testing.assert_close(batch["inputs"].sum(dim=1), torch.ones(config.batch_size))
    with torch.inference_mode():
        for variant in config.variants:
            model = build_model(variant, wires=1, tokens=len(WIRES), parameters=4).eval()
            assert torch.isfinite(model(batch)).all()


def test_single_qubit_simulator_agrees_with_independent_pygsti_channels():
    import numpy as np
    from pygsti.circuits import Circuit
    from pygsti.modelpacks import smq1Q_XYI
    from pygsti.tools import unitary_to_pauligate

    model = smq1Q_XYI.target_model()
    theta = (0.08, 0.012, -0.04, 0.007)
    x = np.array([[0, 1], [1, 0]])
    y = np.array([[0, -1j], [1j, 0]])
    for label in model.operations:
        if label.name == "COMPOUND":
            unitary, rate = np.eye(2), theta[1]
        else:
            angle, rate, pauli = (*theta[:2], x) if label.name == "Gxpi2" else (*theta[2:], y)
            half_angle = (angle + math.pi / 2) / 2
            unitary = math.cos(half_angle) * np.eye(2) - 1j * math.sin(half_angle) * pauli
        model.operations[label] = np.diag([1, 1 - rate, 1 - rate, 1 - rate]) @ unitary_to_pauligate(unitary)
    circuits = [*smq1Q_XYI.prep_fiducials(), Circuit([()], line_labels=(0,))]
    sequences = [parse_pygsti(circuit) for circuit in circuits]
    assert all((gate,) in sequences for gate in GATE_IDS.values())
    depth = max(map(len, sequences))
    padded = torch.tensor([circuit + (0,) * (depth - len(circuit)) for circuit in sequences])
    expected = torch.tensor([[model.probabilities(circuit)[(outcome,)] for outcome in ("0", "1")]
                             for circuit in circuits], dtype=torch.float64)
    parameters = torch.tensor([theta] * len(circuits), dtype=torch.float64, requires_grad=True)
    predicted = ProbabilitySimulator()(parameters, padded)
    torch.testing.assert_close(predicted, expected, atol=1e-10, rtol=1e-8)
    predicted[:, 0].sum().backward()
    assert torch.isfinite(parameters.grad).all()
    assert parameters.grad.abs().sum(dim=0).min() > 0
