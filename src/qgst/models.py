"""R-GCN and sequence Transformer with matched outcome inputs."""

import math

import torch
from torch import nn
from torch_geometric.nn import RGCNConv, global_mean_pool

from qgst.config import VARIANTS
from qgst.two_qubit.physics import GATES, PARAMETERS

GATE_TOKEN_COUNT = len(GATES)
PARAMETER_COUNT = len(PARAMETERS)


def parameter_head(width, parameters):
    """Build the shared head for alternating angle and depolarization logits."""
    head = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, parameters))
    nn.init.zeros_(head[-1].weight)
    nn.init.zeros_(head[-1].bias)
    with torch.no_grad():
        head[-1].bias[1::2] = 0.2  # Initialize depolarization inside the unclamped interval
    return head


class GraphModel(nn.Module):
    """Estimate gate noise from circuit graphs and observed frequencies using an R-GCN."""

    def __init__(self, *, spatial=True, adaln=True, wires=2, tokens=GATE_TOKEN_COUNT, max_depth=32,
                 parameters=PARAMETER_COUNT):
        super().__init__()
        width = 128
        self.spatial = spatial
        self.adaln = adaln
        self.max_depth = max_depth
        self.gate = nn.Embedding(tokens, width)
        self.wire = nn.Embedding(wires, width)
        self.position = nn.Linear(1, width)
        self.layers = nn.ModuleList(RGCNConv(width, width, min(wires, 2)) for _ in range(3))
        self.norms = nn.ModuleList(nn.LayerNorm(width, elementwise_affine=False) for _ in range(3))
        self.modulations = nn.ModuleList()
        if adaln:
            for _ in self.layers:
                modulation = nn.Sequential(nn.Linear(2**wires, width), nn.SiLU(), nn.Linear(width, 2 * width))
                nn.init.zeros_(modulation[-1].weight)
                nn.init.zeros_(modulation[-1].bias)
                self.modulations.append(modulation)
        self.observation = nn.Linear(2**wires, width)
        self.head = parameter_head(width, parameters)

    def forward(self, batch):
        """Return gate-noise logits from a batch of graphs and observed frequencies."""
        graph = batch["graph"]
        edges, relation = graph.edge_index, graph.edge_type
        if not self.spatial:
            temporal = relation == 0
            edges, relation = edges[:, temporal], relation[temporal]
        nodes = self.gate(graph.gate) + self.wire(graph.wire) + self.position(graph.position[:, None] / self.max_depth)
        for i, (layer, norm) in enumerate(zip(self.layers, self.norms, strict=True)):
            update = norm(layer(nodes, edges, relation))
            if self.adaln:
                scale, shift = self.modulations[i](batch["inputs"]).chunk(2, dim=-1)
                # Apply each circuit's modulation to all its nodes
                update = update * (1 + scale[graph.batch]) + shift[graph.batch]
            nodes = nodes + torch.nn.functional.silu(update)
        pooled = global_mean_pool(nodes, graph.batch)
        return self.head(pooled + self.observation(batch["inputs"]))


class TransformerModel(nn.Module):
    """Estimate gate noise from position-encoded sequences and observed frequencies."""

    def __init__(self, *, wires=2, tokens=GATE_TOKEN_COUNT, max_depth=32, parameters=PARAMETER_COUNT):
        super().__init__()
        width = 64
        positions = torch.arange(max_depth).unsqueeze(1)
        frequencies = torch.exp(torch.arange(0, width, 2) * (-math.log(10000) / width))
        phase = positions * frequencies
        encoding = torch.stack((phase.sin(), phase.cos()), dim=-1).flatten(1)
        self.register_buffer("encoding", encoding, persistent=False)
        self.embedding = nn.Embedding(tokens, width)
        layer = nn.TransformerEncoderLayer(width, 4, batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, 3, enable_nested_tensor=False)
        self.observation = nn.Linear(2**wires, width)
        self.head = parameter_head(width, parameters)

    def forward(self, batch):
        """Return gate-noise logits from a batch of padded sequences and observed frequencies."""
        sequence, padding = batch["sequence"], batch["padding"]
        positions = self.encoding[:sequence.size(1)]
        encoded = self.encoder(self.embedding(sequence) + positions, src_key_padding_mask=padding)
        active = (~padding).unsqueeze(-1)
        pooled = (encoded * active).sum(dim=1) / active.sum(dim=1)
        return self.head(pooled + self.observation(batch["inputs"]))


def build_model(variant, **dimensions):
    """Build the architecture and apply the requested graph ablation."""
    settings = VARIANTS[variant]
    if settings.architecture == "transformer":
        return TransformerModel(**dimensions)
    return GraphModel(spatial=settings.spatial, adaln=settings.adaln, **dimensions)
