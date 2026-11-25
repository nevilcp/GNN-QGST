"""Batch saved GST circuits, graphs, and finite-shot observations."""

import torch
from torch.utils.data import DataLoader, Dataset
from torch_geometric.data import Batch, Data


def sample_observations(model, circuits, outcomes, shots, rng):
    """Draw independent input and target counts in computational-basis order."""
    from pygsti.data import simulate_data

    draws = [
        simulate_data(model, circuits, shots, sample_error="multinomial", seed=int(rng.integers(0, 2**31)))
        for _ in range(2)
    ]
    arrays = [
        [[int(draw[circuit].counts.get((outcome,), 0)) for outcome in outcomes] for circuit in circuits]
        for draw in draws
    ]
    if not all(sum(row) == shots for array in arrays for row in array):
        raise RuntimeError("pyGSTi outcome labels or shot totals do not match the data schema")
    return arrays


def split_gate_sets(noise_draws, rng):
    """Assign whole gate sets to disjoint test, validation, and training splits."""
    order = rng.permutation(noise_draws).tolist()
    size = max(1, noise_draws // 5)
    return {"test": order[:size], "validation": order[size:2 * size], "train": order[2 * size:]}


def circuit_graph(circuit, gate_wires):
    """Encode one node per active wire in each serial gate."""
    # Relation 0 follows a wire. Relation 1 links controlled-phase nodes bidirectionally
    gates, wires, positions, edges, relations = [], [], [], [], []
    previous = {}
    for depth, gate in enumerate(circuit):
        start = len(gates)
        active_wires = gate_wires[gate]
        for wire in active_wires:
            node = len(gates)
            gates.append(gate)
            wires.append(wire)
            positions.append(depth)
            if wire in previous:
                edges.append((previous[wire], node))
                relations.append(0)
            previous[wire] = node
        if gate != 0 and len(active_wires) == 2:
            edges.extend(((start, start + 1), (start + 1, start)))
            relations.extend((1, 1))
    return Data(
        gate=torch.tensor(gates, dtype=torch.long),
        wire=torch.tensor(wires, dtype=torch.long),
        position=torch.tensor(positions, dtype=torch.float32),
        edge_index=torch.tensor(edges, dtype=torch.long).reshape(-1, 2).T.contiguous(),
        edge_type=torch.tensor(relations, dtype=torch.long),
        num_nodes=len(gates),
    )


class CircuitDataset(Dataset):
    """Index all circuit observations in one gate-set split, optionally capped by depth."""

    def __init__(self, artifact, split, gate_wires, max_depth=None):
        self.artifact = artifact
        self.circuits = [tuple(c) for c in artifact["circuits"]]
        self.graphs = [circuit_graph(c, gate_wires) for c in self.circuits]
        self.indices = [
            (group, idx) for group in artifact["split"][split]
            for idx, circuit in enumerate(self.circuits)
            if max_depth is None or len(circuit) <= max_depth
        ]

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        group, idx = self.indices[index]
        draw = self.artifact["groups"][group]
        return (self.circuits[idx], self.graphs[idx], draw["inputs"][idx], draw["targets"][idx],
                draw["parameters"], group, idx)


def collate(rows):
    """Batch circuits, graphs, and observations for both model families."""
    circuits, graphs, inputs, targets, parameters, groups, circuit_ids = zip(*rows, strict=True)
    lengths = torch.tensor([len(c) for c in circuits])
    # Pad with the simulator's identity token and mask padded positions for the Transformer
    sequence = torch.zeros((len(rows), int(lengths.max())), dtype=torch.long)
    padding = torch.arange(sequence.size(1))[None, :] >= lengths[:, None]
    sequence[~padding] = torch.tensor([gate for circuit in circuits for gate in circuit])
    inputs = torch.tensor(inputs, dtype=torch.float32)
    targets = torch.tensor(targets, dtype=torch.float32)
    return {
        "graph": Batch.from_data_list(graphs),
        "sequence": sequence,
        "padding": padding,
        "inputs": inputs / inputs.sum(dim=1, keepdim=True),
        "counts": targets,
        "parameters": torch.tensor(parameters, dtype=torch.float32),
        "group_id": torch.tensor(groups),
        "circuit_id": torch.tensor(circuit_ids),
        "depth": lengths,
    }


def loader(dataset, config, shuffle=False):
    """Build batches with reproducible shuffling when requested."""
    return DataLoader(
        dataset, batch_size=config.batch_size, shuffle=shuffle, collate_fn=collate,
        generator=torch.Generator().manual_seed(config.seed) if shuffle else None,
    )


def on_device(batch, device):
    """Move each tensor and the batched graph to the selected device."""
    return {key: value.to(device) for key, value in batch.items()}
