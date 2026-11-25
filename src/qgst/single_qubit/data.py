"""Design one-wire GST circuits and generate finite-shot observations."""

from collections import defaultdict, deque

import numpy as np
import torch

from qgst.data import sample_observations, split_gate_sets
from qgst.single_qubit.physics import GATES, ProbabilitySimulator

OUTCOMES = ("0", "1")
GATE_IDS = {name: index for index, name in enumerate(GATES[1:], start=1)}


def parse_pygsti(circuit):
    """Read serial gate IDs from a one-wire pyGSTi circuit."""
    gates = []
    for layer in circuit.layertup:
        if layer.name not in GATE_IDS or layer.sslbls not in (None, (0,)) or (
            layer.name == "COMPOUND" and layer.components
        ):
            raise ValueError(f"Unexpected gate in a single-qubit circuit: {layer}")
        gates.append(GATE_IDS[layer.name])
    return tuple(gates)


def design_circuits(model, max_depth, count, rng):
    """Select depth-stratified sequences from the pyGSTi one-qubit design."""
    from pygsti.circuits import create_lsgst_circuits
    from pygsti.modelpacks import smq1Q_XYI

    depths = sorted({max_depth, *(2**p for p in range(max_depth.bit_length()))})
    candidates = create_lsgst_circuits(
        model, smq1Q_XYI.prep_fiducials(), smq1Q_XYI.meas_fiducials(), smq1Q_XYI.germs(lite=True), depths,
    )
    buckets = defaultdict(dict)
    for circuit in candidates:
        sequence = parse_pygsti(circuit)
        if 0 < len(sequence) <= max_depth:
            buckets[len(sequence)].setdefault(sequence, circuit)
    if count > sum(map(len, buckets.values())):
        raise ValueError("Requested more circuits than the single-qubit GST design contains")
    queues = deque()
    for _, bucket in sorted(buckets.items()):
        rows = sorted(bucket.items())
        queues.append(deque(rows[i] for i in rng.permutation(len(rows))))
    selected = []
    # Draw one circuit per depth before taking a second from any depth
    while len(selected) < count:
        queue = queues.popleft()
        selected.append(queue.popleft())
        if queue:
            queues.append(queue)
    sequences, circuits = zip(*selected, strict=True)
    return list(sequences), list(circuits)


def generate(config):
    """Generate independent input and target counts for each sampled gate set."""
    import pygsti
    from pygsti.modelpacks import smq1Q_XYI

    rng = np.random.default_rng(config.seed)
    model = smq1Q_XYI.target_model()
    circuits, pygsti_circuits = design_circuits(model, config.max_depth, config.circuits, rng)
    truth = np.empty((config.noise_draws, 4))
    truth[:, ::2] = rng.uniform(-0.1, 0.1, size=(config.noise_draws, 2))
    truth[:, 1::2] = rng.uniform(0, 0.02, size=(config.noise_draws, 2))
    channels = ProbabilitySimulator().channels(torch.from_numpy(truth)).numpy()
    groups = []
    for theta, gate_channels in zip(truth, channels, strict=True):
        for label in model.operations:
            model.operations[label] = gate_channels[GATE_IDS[label.name]]
        inputs, targets = sample_observations(model, pygsti_circuits, OUTCOMES, config.shots, rng)
        groups.append({"parameters": theta.tolist(), "inputs": inputs, "targets": targets})
    return {
        "schema": 1,
        "generator_version": pygsti.__version__,
        "shots": config.shots,
        "circuits": circuits,
        "groups": groups,
        "split": split_gate_sets(config.noise_draws, rng),
    }
