"""Select the circuit design and simulator for each GST experiment."""

from collections.abc import Callable
from dataclasses import dataclass

from torch import nn

from qgst.artifacts import read_json
from qgst.config import Config
from qgst.models import build_model
from qgst.run import SINGLE_QUBIT, TWO_QUBIT


@dataclass(frozen=True)
class Scenario:
    """Supply the qubit-specific inputs to the shared experiment stages."""

    experiment: str
    qubits: int
    gate_wires: tuple[tuple[int, ...], ...]
    parameter_count: int
    simulator: type[nn.Module]
    generate: Callable[[Config], dict]

    def read_config(self, path):
        """Load the shared configuration and validate the supported ablations."""
        try:
            config = Config(**read_json(path))
        except TypeError as error:
            raise ValueError(f"Invalid experiment configuration: {path}") from error
        if self.qubits == 1 and "no_spatial" in config.variants:
            raise ValueError("The no_spatial variant requires a two-qubit circuit")
        return config

    def build_model(self, variant):
        """Build the selected model with this circuit vocabulary and readout size."""
        return build_model(variant, wires=self.qubits, tokens=len(self.gate_wires), parameters=self.parameter_count)


def get_scenario(experiment):
    """Return the setup for a single- or two-qubit run."""
    if experiment == SINGLE_QUBIT:
        from qgst.single_qubit import data, physics

        return Scenario(SINGLE_QUBIT, 1, physics.WIRES, len(physics.PARAMETERS), physics.ProbabilitySimulator, data.generate)
    if experiment == TWO_QUBIT:
        from qgst.two_qubit import data, physics

        return Scenario(TWO_QUBIT, 2, physics.WIRES, len(physics.PARAMETERS), physics.ProbabilitySimulator, data.generate)
    raise ValueError(f"Unknown experiment: {experiment}")
