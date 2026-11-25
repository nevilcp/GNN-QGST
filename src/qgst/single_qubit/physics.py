"""Differentiable single-qubit channels in the normalized Pauli basis."""

import math

import torch
from torch import nn

from qgst.physics import born_probabilities

GATES = ("padding", "COMPOUND", "Gxpi2", "Gypi2")
WIRES = ((0,),) * len(GATES)
PARAMETERS = ("x_angle", "x_depol", "y_angle", "y_depol")


def rotation_x(theta):
    """Return Pauli transfer matrices for X rotations in radians."""
    matrix = theta.new_zeros((len(theta), 4, 4))
    matrix[:, 0, 0] = matrix[:, 1, 1] = 1
    matrix[:, 2, 2] = matrix[:, 3, 3] = theta.cos()
    matrix[:, 2, 3] = -theta.sin()
    matrix[:, 3, 2] = theta.sin()
    return matrix


def rotation_y(theta):
    """Return Pauli transfer matrices for Y rotations in radians."""
    matrix = theta.new_zeros((len(theta), 4, 4))
    matrix[:, 0, 0] = matrix[:, 2, 2] = 1
    matrix[:, 1, 1] = matrix[:, 3, 3] = theta.cos()
    matrix[:, 1, 3] = theta.sin()
    matrix[:, 3, 1] = -theta.sin()
    return matrix


def depolarization(rate):
    """Return transfer matrices that contract the Bloch vector by one minus the rate."""
    matrix = rate.new_zeros((len(rate), 4, 4))
    matrix[:, 0, 0] = 1
    matrix[:, 1, 1] = matrix[:, 2, 2] = matrix[:, 3, 3] = 1 - rate
    return matrix


class ProbabilitySimulator(nn.Module):
    """Predict binary outcomes with ideal preparation and measurement."""

    def __init__(self):
        super().__init__()
        effects = torch.tensor([[1, 0, 0, 1], [1, 0, 0, -1]], dtype=torch.float64) / math.sqrt(2)
        self.register_buffer("effects", effects, persistent=False)

    def channels(self, parameters):
        """Build transfer matrices for padding, idle, X, and Y in that order."""
        x_angle, x_rate, y_angle, y_rate = parameters.to(self.effects.dtype).unbind(dim=1)
        identity = torch.eye(4, device=parameters.device, dtype=self.effects.dtype).expand(len(parameters), -1, -1)
        # The physical idle shares the X depolarization rate
        idle = depolarization(x_rate)
        x = idle @ rotation_x(x_angle + math.pi / 2)
        y = depolarization(y_rate) @ rotation_y(y_angle + math.pi / 2)
        return torch.stack((identity, idle, x, y), dim=1)

    def forward(self, parameters, circuits):
        """Simulate circuits from physical parameters and return probabilities in their dtype."""
        return self.probabilities(self.channels(parameters), circuits).to(parameters.dtype)

    def probabilities(self, channels, circuits):
        """Return computational-basis probabilities in 0, 1 order."""
        return born_probabilities(self.effects, channels, circuits).clamp(0, 1)
