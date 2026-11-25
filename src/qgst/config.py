"""Resolved settings and named variants for GST runs."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Variant:
    """Describe the architecture and ablation settings."""

    architecture: str = "graph"
    spatial: bool = True
    adaln: bool = True
    curriculum: bool = True


VARIANTS = {
    "gnn": Variant(),
    "transformer": Variant(architecture="transformer"),
    "no_spatial": Variant(spatial=False),
    "no_adaln": Variant(adaln=False),
    "no_curriculum": Variant(curriculum=False),
}
BASE_MODELS = ("gnn", "transformer")


def comparison_models(names):
    """Select the available main models or fall back to the supplied variants."""
    return [name for name in BASE_MODELS if name in names] or list(names)


@dataclass(frozen=True)
class Config:
    """Store the generation and training settings for all variants in a run."""

    seed: int
    noise_draws: int
    circuits: int
    max_depth: int
    shots: int
    epochs: int
    batch_size: int
    learning_rate: float
    weight_decay: float
    physics_weight: float
    variants: list[str]

    def __post_init__(self):
        if (
            self.noise_draws < 3 or self.circuits < 1 or not 1 <= self.max_depth <= 32
            or min(self.shots, self.epochs, self.batch_size) < 1
            or self.learning_rate <= 0 or min(self.weight_decay, self.physics_weight) < 0
        ):
            raise ValueError("Invalid dataset or training settings")
        if not self.variants or len(set(self.variants)) != len(self.variants):
            raise ValueError("Provide a unique list of experiment variants")
        if set(self.variants) - set(VARIANTS):
            raise ValueError(f"Unknown variant; choose from {tuple(VARIANTS)}")
