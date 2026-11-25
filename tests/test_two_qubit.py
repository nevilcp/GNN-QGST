import math

import numpy as np
import pytest
import torch

from qgst.metrics import measure
from qgst.training import physics_loss
from qgst.two_qubit.data import circuit_graph, design_circuits
from qgst.two_qubit.physics import (
    ProbabilitySimulator,
    pauli_basis,
    physical_parameters,
)


def test_ideal_gate_probabilities_and_gradient():
    simulator = ProbabilitySimulator()
    theta = torch.zeros((3, 6), requires_grad=True)
    circuits = torch.tensor([[1, 1], [3, 0], [1, 3]])
    expected = torch.tensor([[0, 0, 1, 0], [0.5, 0.5, 0, 0], [0.25] * 4])
    result = simulator(theta, circuits)
    torch.testing.assert_close(result, expected)
    result[1, 0].backward()
    assert theta.grad[1, 0] != 0


def test_bounded_channels_choi_is_positive_and_trace_preserving():
    simulator = ProbabilitySimulator()
    logits = torch.tensor([[-10.0, -10, 10, 10, 0, 10], [0.1, 0.2, -0.3, 0.4, 0.5, 0.6]])
    matrices = simulator.channels(physical_parameters(logits)).to(torch.complex128)
    basis = pauli_basis()
    choi = torch.einsum("...ij,iab,jdc->...cadb", matrices, basis, basis)
    partial_trace = torch.einsum("...cada->...cd", choi)
    torch.testing.assert_close(partial_trace, torch.eye(4, dtype=partial_trace.dtype).expand_as(partial_trace))
    eigenvalues = torch.linalg.eigvalsh(choi.reshape(-1, 16, 16))
    assert eigenvalues.min() > -1e-10


def test_spatial_edges_connect_only_entangling_gate_nodes():
    graph = circuit_graph([1, 3, 5, 4])
    spatial = graph.edge_index[:, graph.edge_type == 1]
    assert spatial.tolist() == [[2, 3], [3, 2]]
    assert graph.edge_index[:, graph.edge_type == 0].tolist() == [[0, 1, 3], [2, 3, 4]]


def test_metrics_handle_zero_frequency():
    probabilities = torch.tensor([[0.5, 0.5, 0, 0]])
    counts = torch.tensor([[50, 50, 0, 0]])
    metrics = measure(probabilities, counts)
    for metric in ("kl", "mse", "pearson_chi2", "reduced_chi2", "tvd"):
        assert metrics[metric].item() == 0
    assert metrics["nll_per_shot"].item() == pytest.approx(0.693147)


def test_loss_uses_physical_parameters_and_norms_from_equation_18():
    predicted = torch.tensor([[0.4, 0.6], [0.2, 0.8]])
    observed = torch.tensor([[0.5, 0.5], [0.5, 0.5]])
    parameters = torch.tensor([[0.02, 0.01], [-0.04, 0.03]])
    loss, probability_error, penalty = physics_loss(predicted, observed, parameters, weight=0.2)
    assert probability_error.item() == pytest.approx(0.1)
    assert penalty.item() == pytest.approx(0.05)
    assert loss.item() == pytest.approx(0.11)


def test_noisy_ptm_agrees_with_independent_density_matrix_evolution():
    dtype = torch.complex128
    identity = torch.eye(2, dtype=dtype)
    x = torch.tensor([[0, 1], [1, 0]], dtype=dtype)
    y = torch.tensor([[0, -1j], [1j, 0]], dtype=dtype)
    z = torch.diag(torch.tensor([1, -1], dtype=dtype))
    theta = torch.tensor([[0.04, 0.007, -0.03, 0.004, 0.06, 0.003]], dtype=torch.float64)
    sequence = [1, 4, 5, 2, 3, 5, 4]
    state = torch.diag(torch.tensor([1, 0, 0, 0], dtype=dtype))
    for gate in sequence:
        if gate == 5:
            phase = (1j * (math.pi + theta[0, 4])).exp()
            unitary = torch.diag(torch.cat((phase.new_ones(3), phase[None])))
            state = (1 - theta[0, 5]) * (unitary @ state @ unitary.mH)
            state += theta[0, 5] * torch.eye(4, dtype=dtype) / 4
        else:
            angle_index = 0 if gate in (1, 3) else 2
            rotation = x if angle_index == 0 else y
            unitary = torch.matrix_exp(-0.5j * (math.pi / 2 + theta[0, angle_index]) * rotation)
            factors = [torch.kron(p, identity) if gate < 3 else torch.kron(identity, p)
                       for p in (unitary, identity, x, y, z)]
            unitary, *twirl = factors
            state = unitary @ state @ unitary.mH
            rate = theta[0, angle_index + 1]
            state = (1 - rate) * state + rate * sum(p @ state @ p for p in twirl) / 4
    simulated = ProbabilitySimulator()(theta, torch.tensor([sequence]))
    torch.testing.assert_close(simulated[0], state.diagonal().real)


def test_full_circuit_design_is_locally_sensitive_to_all_six_parameters():
    circuits = design_circuits(32, 256, np.random.default_rng(42))
    assert len(set(circuits)) == 256
    lengths = [len(circuit) for circuit in circuits]
    assert min(lengths) == 1
    assert max(lengths) == 32
    padded = torch.tensor([c + (0,) * (32 - len(c)) for c in circuits])
    simulator = ProbabilitySimulator()
    theta = torch.tensor([0.01, 0.005, -0.02, 0.005, 0.03, 0.005], dtype=torch.float64)
    step = 1e-5 * torch.eye(len(theta), dtype=theta.dtype)
    perturbations = torch.cat((theta + step, theta - step))
    sequences = padded.repeat(len(perturbations), 1)
    probs = simulator(perturbations.repeat_interleave(len(circuits), dim=0), sequences)
    positive, negative = probs.reshape(len(perturbations), -1).chunk(2)
    jacobian = (positive - negative) / 2e-5
    assert torch.linalg.matrix_rank(jacobian) == 6


def test_pygsti_agrees_with_noisy_ptm_simulator():
    import pygsti

    from qgst.two_qubit.data import OUTCOMES
    from qgst.two_qubit.physics import GATES

    simulator = ProbabilitySimulator()
    theta = torch.tensor([[0.04, 0.007, -0.03, 0.004, 0.02, 0.001]], dtype=torch.float64)
    sequence = [1, 3, 5, 2, 4]
    model = pygsti.models.create_explicit_model_from_expressions(
        (0, 1), GATES, ["I(0)"] * len(GATES), basis="pp"
    )
    for gate, channel in zip(GATES, simulator.channels(theta)[0].numpy(), strict=True):
        model.operations[gate] = channel
    circuit = pygsti.circuits.Circuit([GATES[g] for g in sequence])
    probabilities = model.probabilities(circuit)
    expected = torch.tensor([[probabilities[(o,)] for o in OUTCOMES]], dtype=torch.float64)
    result = simulator(theta, torch.tensor([sequence]))
    torch.testing.assert_close(result, expected)
