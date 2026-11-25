"""Shared parameter bounds and circuit propagation for GST simulators."""

import torch


def physical_parameters(logits):
    """Convert logits to alternating angle offsets in radians and depolarization rates."""
    angles = 0.2 * logits[..., ::2].clamp(-2.0, 2.0)
    rates = 0.025 * logits[..., 1::2].clamp(0.0, 2.0)
    return torch.stack((angles, rates), dim=-1).flatten(-2)


def born_probabilities(effects, channels, circuits):
    """Propagate the ideal all-zero state through each serial circuit and measure it."""
    state = effects[0].expand(len(channels), -1)
    rows = torch.arange(len(channels), device=channels.device)
    for gate in circuits.unbind(dim=1):
        state = (channels[rows, gate] @ state.unsqueeze(-1)).squeeze(-1)
    return state @ effects.T
