"""Differentiable two-qubit channels in the normalized Pauli basis."""

import math

import torch
from torch import nn

from qgst.physics import born_probabilities
from qgst.physics import physical_parameters as physical_parameters

GATES = ("Gi", "Gx0", "Gy0", "Gx1", "Gy1", "Gcz")
WIRES = ((0, 1), (0,), (0,), (1,), (1,), (0, 1))
PARAMETERS = ("x_angle", "x_depol", "y_angle", "y_depol", "cz_angle", "cz_depol")


def pauli_basis():
    """Return the orthonormal two-qubit Pauli products in lexicographic I, X, Y, Z order."""
    identity = torch.eye(2, dtype=torch.complex128)
    x = torch.tensor([[0, 1], [1, 0]], dtype=torch.complex128)
    y = torch.tensor([[0, -1j], [1j, 0]], dtype=torch.complex128)
    z = torch.diag(torch.tensor([1, -1], dtype=torch.complex128))
    paulis = (identity, x, y, z)
    return torch.stack([torch.kron(a, b) / 2 for a in paulis for b in paulis])


class ProbabilitySimulator(nn.Module):
    """Propagate ideal state preparation through noisy gates in the normalized Pauli basis."""

    def __init__(self):
        super().__init__()
        basis = pauli_basis()
        identity = torch.eye(4, dtype=basis.dtype)
        effects = basis.diagonal(dim1=-2, dim2=-1).T.real.contiguous()
        self.register_buffer("effects", effects, persistent=False)
        # Expand the channel using U(a) = (I - P) + exp(i a) P up to global phase
        projectors = torch.cat((identity / 2 - basis[[4, 8, 1, 2]],
                               torch.diag(identity[-1])[None]))
        complement = identity - projectors
        projected = projectors[:, None] @ basis
        remaining = complement[:, None] @ basis
        cross = projected @ complement[:, None]
        terms = torch.stack((
            projected @ projectors[:, None] + remaining @ complement[:, None],
            cross + cross.mH,
            1j * (cross - cross.mH),
        ))
        coefficients = torch.einsum("iuv,tgjvu->tgij", basis, terms).real.contiguous()
        self.register_buffer("coefficients", coefficients, persistent=False)
        # Depolarization contracts Pauli products with nonidentity support on the affected wires
        index = torch.arange(16)
        supports = torch.stack((index // 4 != 0, index % 4 != 0, index != 0))
        self.register_buffer("supports", supports[[0, 0, 1, 1, 2]], persistent=False)

    def channels(self, parameters):
        """Build transfer matrices with shape (batch, gate, 16, 16)."""
        # X and Y share their noise parameters across wires
        angles = parameters[:, [0, 2, 0, 2, 4]].to(self.coefficients.dtype)
        angles = angles + angles.new_tensor([math.pi / 2] * 4 + [math.pi])
        constant, cosine, sine = self.coefficients
        ptm = constant + angles.cos()[..., None, None] * cosine + angles.sin()[..., None, None] * sine
        rates = parameters[:, [1, 3, 1, 3, 5]]
        ptm = ptm * (1 - rates[..., None] * self.supports)[..., None]
        idle = torch.eye(16, device=parameters.device, dtype=ptm.dtype)
        return torch.cat((idle.expand(len(parameters), 1, -1, -1), ptm), dim=1)

    def forward(self, parameters, circuits):
        """Simulate circuits from physical parameters and return probabilities in their dtype."""
        return self.probabilities(self.channels(parameters), circuits).to(parameters.dtype)

    def probabilities(self, channels, circuits):
        """Return computational-basis probabilities in 00, 01, 10, 11 order."""
        return born_probabilities(self.effects, channels, circuits)
