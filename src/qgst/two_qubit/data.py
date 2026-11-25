"""GST circuit design, noisy pyGSTi observations, and model inputs."""

from itertools import product

import numpy as np
import torch

from qgst.data import circuit_graph as build_graph
from qgst.data import sample_observations, split_gate_sets
from qgst.two_qubit.physics import GATES, WIRES, ProbabilitySimulator

OUTCOMES = ("00", "01", "10", "11")


def design_circuits(max_depth, count, rng):
    """Sample fiducial–germ–fiducial circuits by depth and entangling-gate presence."""
    wire0 = [(), (1,), (2,), (1, 1)]
    wire1 = [(), (3,), (4,), (3, 3)]
    fiducials = [a + b for a, b in product(wire0, wire1)]
    germs = [(i,) for i in range(len(GATES))]
    germs += [(1, 2), (3, 4), (1, 5), (4, 5), (1, 3, 5), (2, 4, 5)]
    by_depth = {depth: set() for depth in range(1, max_depth + 1)}
    lengths = sorted({max_depth, *(2**p for p in range(max_depth.bit_length()))})
    for length, germ, prep, measure in product(lengths, germs, fiducials, fiducials):
        sequence = prep + germ * (length // len(germ)) + measure
        if 0 < len(sequence) <= max_depth:
            by_depth[len(sequence)].add(sequence)
    buckets = []
    for candidates in by_depth.values():
        for entangling in (True, False):
            choices = [c for c in sorted(candidates) if (5 in c) == entangling]
            if choices:
                buckets.append([choices[i] for i in rng.permutation(len(choices))])
    if count > sum(map(len, buckets)):
        raise ValueError("Requested more circuits than the GST design contains")
    result = []
    while len(result) < count:
        for bucket in buckets:
            if bucket and len(result) < count:
                result.append(bucket.pop())
    return result


def generate(config):
    """Draw one physical gate set per group and sample two independent shot sets."""
    import pygsti

    rng = np.random.default_rng(config.seed)
    circuits = design_circuits(config.max_depth, config.circuits, rng)
    pygsti_circuits = [pygsti.circuits.Circuit([GATES[i] for i in c]) for c in circuits]
    # Use identity placeholders before installing the sampled transfer matrices
    model = pygsti.models.create_explicit_model_from_expressions(
        (0, 1), GATES, ["I(0)"] * len(GATES), basis="pp"
    )
    truth = np.empty((config.noise_draws, 6))
    truth[:, ::2] = rng.uniform(-0.05, 0.05, size=(config.noise_draws, 3))
    truth[:, 1::2] = rng.uniform(0.0001, 0.01, size=(config.noise_draws, 3))
    channels = ProbabilitySimulator().channels(torch.from_numpy(truth)).numpy()
    groups = []
    for theta, gate_channels in zip(truth, channels, strict=True):
        for name, channel in zip(GATES, gate_channels, strict=True):
            model.operations[name] = channel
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


def circuit_graph(circuit, gate_wires=WIRES):
    """Encode gate nodes for a two-qubit circuit."""
    return build_graph(circuit, gate_wires)
