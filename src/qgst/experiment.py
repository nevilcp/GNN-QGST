"""Run the same generation, training, and evaluation stages for either experiment."""

from dataclasses import asdict

from qgst.artifacts import read_json
from qgst.evaluation import evaluate_variants
from qgst.run import TWO_QUBIT, open_run
from qgst.runtime import require_cuda
from qgst.scaling import benchmark_scaling
from qgst.scenario import get_scenario
from qgst.training import train_variants


def create_run(config_path, run, experiment=TWO_QUBIT):
    """Generate the dataset in a fresh run directory and record its checksum."""
    if run.exists():
        raise FileExistsError(f"Choose a fresh run directory: {run}")
    scenario = get_scenario(experiment)
    config = scenario.read_config(config_path)
    artifact = scenario.generate(config)
    run.mkdir(parents=True, exist_ok=False)
    with open_run(run, experiment=experiment, initialize=True) as saved, saved.stage("generate") as outputs:
        saved.write_inputs(asdict(config), artifact, outputs)


def run_stage(stage, run, device):
    """Run one stage using the experiment and inputs recorded in the run directory."""
    device = require_cuda(device)
    requires = {"train": ("generate",), "evaluate": ("train",), "scale": ("generate",)}
    invalidates = ("plot",) if stage == "scale" else ()
    with open_run(run) as saved:
        scenario = get_scenario(saved.experiment or TWO_QUBIT)
        config = scenario.read_config(run / "config.json")
        with saved.stage(stage, requires=requires[stage], invalidates=invalidates) as outputs:
            if stage == "scale":
                benchmark_scaling(run, config, device, outputs, scenario)
            else:
                operation = train_variants if stage == "train" else evaluate_variants
                operation(run, config, read_json(run / "dataset.json"), device, outputs, scenario)
