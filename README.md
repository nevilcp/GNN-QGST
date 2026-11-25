# Graph Neural Networks for Quantum Gate Set Tomography

Can a graph representation of a quantum circuit help estimate gate noise from finite-shot measurements? This unpublished study compares a relational graph neural network (GNN) with a sequence Transformer on simulated gate set tomography (GST) circuits.

The main experiment estimates six coherent-rotation and depolarization parameters for a two-qubit gate set with ideal state preparation and measurement. The repository includes the simulators, training and evaluation code, and the configuration used for the reference benchmark.

[Results](#two-qubit-reference-results) · [Quick Start](#quick-start) · [Reproduction](#reproducing-the-reference-run) · [Methods](#methods-and-validation) · [Single-Qubit Experiments](#single-qubit-experiments) · [Citation](#citation-and-reuse)

## Two-Qubit Reference Results

The [two-qubit reference run](configs/two-qubit/full-reference.json) used seed 44 and an NVIDIA GeForce RTX 4060 Laptop GPU. Each variant trained for 20 epochs and was evaluated on the same 3,072 observations from 12 held-out gate sets.

| Model | KL divergence ↓ | Total variation distance ↓ | Trainable parameters | Circuits/s ↑ |
| --- | ---: | ---: | ---: | ---: |
| Relational GNN | 0.008543 | 0.032830 | 268,038 | 18,956 |
| Sequence Transformer | 0.009690 | 0.035328 | 848,710 | 35,627 |
| GNN without spatial edges | 0.009219 | 0.033850 | 268,038 | 18,927 |
| GNN without adaptive layer normalization | 0.010222 | 0.036679 | 167,046 | 22,220 |
| GNN without depth curriculum | 0.003618 | 0.020589 | 268,038 | 18,402 |

The GNN had **12% lower KL divergence** and about a third of the Transformer’s parameters. The Transformer processed **about 1.9 times as many circuits per second**.

The variant without a depth curriculum had the lowest KL and total variation distance. It saw more training batches at the same epoch count. In 15 test observations it assigned a probability at or below the numerical floor to an outcome that occurred, sharply increasing its Pearson chi-square score.

### Benchmark Scope

Throughput measures warmed-up neural-network forward passes on prepared inputs already on the device. Circuit encoding, data transfer, and physical simulation are outside the timed region. The results come from one seed on one GPU with simulated noise and ideal preparation and measurement. The separate 2–10-qubit scaling probe measures parameter count and forward-pass throughput for untrained networks on synthetic inputs. Tomography accuracy was evaluated only in the one- and two-qubit experiments.

## Quick Start

On Linux, run these commands from the repository root in a local terminal with access to an NVIDIA GPU. Use Python 3.11 or newer and a driver that supports CUDA 13.2. Install the pinned PyTorch wheel from the CUDA index before installing the project.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install 'torch==2.15.0+cu132' --index-url https://download.pytorch.org/whl/cu132
python -m pip install -e .
python -c 'import torch; print(torch.ones(1, device="cuda"), torch.cuda.get_device_name(0))'
qgst single-qubit runs/single-qubit/smoke-local --config configs/single-qubit/smoke.json --device cuda
qgst two-qubit runs/two-qubit/smoke-local --config configs/two-qubit/smoke.json --device cuda
```

Both commands generate data, train the models for one epoch, evaluate on held-out gate sets, time synthetic model forwards, and render plots. Training, evaluation, and scaling require CUDA and default to `cuda`. Use `--device cuda:0` to select a specific GPU. Data generation and plotting run on the host CPU. Choose a fresh run directory for each new dataset.

A successful smoke run produces these files in its run directory.

- `benchmark.csv` with model scores
- `manifest.json` with stage status and checksums
- `figures/benchmarks.png` with the model comparison

## Reproducing the Reference Run

The [full configuration](configs/two-qubit/full.json) uses 256 depth-stratified circuits of up to 32 gate operations and 64 sampled gate sets. Each circuit and gate-set pair has two independent 10,000-shot draws, one for the model input and one for the target. Training, validation, and test use separate gate sets and share the same circuit design. Both model families use the same input counts.

The reference runs used Linux, Python 3.14.4, and PyTorch `2.15.0+cu132`. For a comparable environment, install the CUDA wheel as shown above in a Python 3.14.4 environment, then install the package with the [recorded direct dependency versions](configs/reference-constraints.txt). The two `qgst` commands below run every stage for each full configuration.

```sh
python -m pip install -c configs/reference-constraints.txt -e .
qgst single-qubit runs/single-qubit/full-seed-44 --config configs/single-qubit/full.json --device cuda
qgst two-qubit runs/two-qubit/full-seed-44 --config configs/two-qubit/full.json --device cuda
```

### Checking the Outputs

Each run generates one dataset and reuses it throughout training and evaluation. Compare the dataset SHA-256 and package versions in `environment.json` with the reference before comparing scores. Training scores can vary across software stacks and devices, and throughput depends on the hardware.

Both experiments use the same artifact names and directory layout.

| Output in the run directory | Contents |
| --- | --- |
| `config.json`, `dataset.json`, `environment.json` | Resolved settings, shot counts and split IDs, and software versions with the dataset checksum |
| `benchmark.json`, `benchmark.csv` | Aggregate metrics for each model |
| `physics_references.csv` | Ideal and injected gate sets scored on the same held-out counts |
| `scaling.json`, `scaling.csv` | Results of the separate timing probe |
| `diagnostics.json`, `figures/` | Inputs for the diagnostic plots and the rendered figures |
| `manifest.json` | Completed stages and file checksums |
| `<variant>/` | `weights.pt`, `history.json`, `predictions.json`, `ptm_error.json`, and `ptm_ideal_drift.json` |

## Methods and Validation

The two-qubit graph places a node on each wire a gate acts on. Temporal edges connect successive nodes on the same wire, and spatial edges connect the two nodes of a controlled-phase gate. The GNN conditions its hidden layers on the measured outcome frequencies through adaptive layer normalization. Both model families predict noise parameters for a differentiable Pauli transfer matrix simulator. The training loss combines squared probability error with an L1 penalty on the physical parameters.

### Tests and Linting

The [test suite](tests/) checks both simulators against pyGSTi, verifies the two-qubit channels against independent density-matrix calculations, and checks sensitivity of the two-qubit circuit design to all six parameters. The integration tests exercise both CUDA workflows and their stage checksums. Those tests skip when the GPU is unavailable.

```sh
python -m pip install -e '.[test,lint]'
python -m pytest
ruff check
```

## Single-Qubit Experiments

The single-qubit experiment uses pyGSTi’s one-wire GST design with idle, X, and Y gates. It fits four physical parameters, an angle offset and a depolarization rate for each rotation. The idle gate shares the X depolarization rate. The graph has temporal edges along one wire. The full configuration compares the GNN, Transformer, and the layer-normalization and depth-curriculum ablations.

The single-qubit models train from scratch on their own dataset. As in the two-qubit experiment, entire gate sets are held out and each circuit has independent input and target shot counts. The scaling probe includes a one-qubit model, alongside the same synthetic wider model sizes used by the two-qubit probe.

### Single-Qubit Reference Results

The [single-qubit reference run](configs/single-qubit/full-reference.json) used seed 44 and the NVIDIA GeForce RTX 4060 Laptop GPU. Each model trained for 20 epochs and scored the same 3,072 observations from 12 held-out gate sets.

| Model | KL divergence ↓ | Total variation distance ↓ | Trainable parameters | Circuits/s ↑ |
| --- | ---: | ---: | ---: | ---: |
| Relational GNN | 0.014140 | 0.044561 | 217,220 | 24,175 |
| Sequence Transformer | 0.017057 | 0.050040 | 848,324 | 34,234 |
| GNN without adaptive layer normalization | 0.014476 | 0.046067 | 116,996 | 29,981 |
| GNN without depth curriculum | 0.013881 | 0.035903 | 217,220 | 24,393 |

The GNN had 17% lower KL divergence than the Transformer, and the Transformer processed 1.4 times as many circuits per second. The variant without a depth curriculum had the lowest KL and total variation distance. Across models, 4 to 36 test observations contained an outcome whose predicted probability was at or below the numerical floor. Those observations inflated Pearson chi-square.

### Staged Execution

To run the [full single-qubit configuration](configs/single-qubit/full.json) in stages, select it at generation. The remaining commands read the experiment from the run manifest.

```sh
qgst generate runs/single-qubit/full --experiment single-qubit --config configs/single-qubit/full.json
qgst train runs/single-qubit/full --device cuda
qgst evaluate runs/single-qubit/full --device cuda
qgst scale runs/single-qubit/full --device cuda
qgst plot runs/single-qubit/full
```

## Repository Layout

- Shared execution stages in [`src/qgst/experiment.py`](src/qgst/experiment.py)
- Qubit-specific circuit design and physics in [`src/qgst/single_qubit/`](src/qgst/single_qubit/) and [`src/qgst/two_qubit/`](src/qgst/two_qubit/)
- Run metadata in [`src/qgst/run.py`](src/qgst/run.py)
- Figure generation in [`src/qgst/plotting/`](src/qgst/plotting/)

Local run outputs go under `runs/single-qubit/<run-name>/` or `runs/two-qubit/<run-name>/`. The README tables use the two `full-seed-44` runs. Earlier outputs are kept under each experiment’s `archive/` directory in their original formats. The local draft `report.pdf` documents earlier experiments. Git ignores local runs and the draft report.

## Citation and Reuse

> D Sai Durga Rishi, Dhruv Goyal, and Nevil C Prince. *Graph neural networks for quantum gate set tomography*. Unpublished research software, version 0.1.0.

Include the repository revision and configuration used when citing a result.

Contact the authors through the repository owner for questions about the research, access, or permission to reuse the code.
