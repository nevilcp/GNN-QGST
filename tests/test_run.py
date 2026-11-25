import json
import os
import subprocess
import sys

import pytest
import torch

from qgst.artifacts import write_json
from qgst.run import TWO_QUBIT, open_run


@pytest.mark.parametrize(("experiment", "outcomes"), [("single-qubit", 2), ("two-qubit", 4)])
@pytest.mark.skipif(not torch.cuda.is_available(), reason="QGST compute stages require a CUDA GPU")
def test_staged_cli_rejects_changed_inputs(tmp_path, experiment, outcomes):
    run = tmp_path / "run"
    device = os.environ.get("QGST_TEST_DEVICE", "cuda")
    config = tmp_path / "smoke.json"
    config.write_text(json.dumps({
        "seed": 42, "noise_draws": 3, "circuits": 4, "max_depth": 3, "shots": 100,
        "epochs": 1, "batch_size": 4, "learning_rate": 0.001, "weight_decay": 0.0001,
        "physics_weight": 0.001, "variants": ["gnn"],
    }))

    def command(stage, *args, check=True):
        return subprocess.run(
            [sys.executable, "-m", "qgst.cli", stage, str(run), *args],
            check=check, capture_output=True, text=True,
            env={**os.environ, "MPLCONFIGDIR": str(tmp_path / "matplotlib")},
        )

    selection = ("--experiment", experiment) if experiment == "single-qubit" else ()
    command("generate", "--config", str(config), *selection)
    command("train", "--device", device)
    command("evaluate", "--device", device)
    manifest = json.loads((run / "manifest.json").read_text())
    assert manifest["experiment"] == experiment.replace("-", "_")
    assert list(manifest["stages"]) == ["generate", "train", "evaluate"]
    assert "gnn/weights.pt" in manifest["stages"]["train"]["files"]
    assert {"benchmark.csv", "physics_references.csv", "diagnostics.json"} <= set(
        manifest["stages"]["evaluate"]["files"]
    )
    rows = json.loads((run / "gnn" / "predictions.json").read_text())
    assert len(rows) == 4
    assert all(len(row["observed"]) == len(row["predicted"]) == outcomes for row in rows)
    checkpoint = run / "gnn" / "weights.pt"
    original_weights = checkpoint.read_bytes()
    checkpoint.write_bytes(original_weights + b"changed")
    rejected = command("evaluate", "--device", device, check=False)
    assert rejected.returncode == 1
    assert "weights.pt" in rejected.stderr
    checkpoint.write_bytes(original_weights)

    command("plot")
    assert (run / "figures" / "benchmarks.png").is_file()
    manifest = json.loads((run / "manifest.json").read_text())
    assert manifest["stages"]["plot"]["requires"] == ["evaluate"]

    dataset_path = run / "dataset.json"
    dataset = json.loads(dataset_path.read_text())
    dataset["split"]["test"], dataset["split"]["validation"] = dataset["split"]["validation"], dataset["split"]["test"]
    dataset_path.write_text(json.dumps(dataset))
    for stage in ("train", "evaluate", "scale", "plot"):
        options = () if stage == "plot" else ("--device", device)
        rejected = command(stage, *options, check=False)
        assert rejected.returncode == 1
        assert "checksum differs" in rejected.stderr
        assert "dataset.json" in rejected.stderr


def test_cli_rejects_cpu_before_creating_a_run(tmp_path):
    run = tmp_path / "run"
    rejected = subprocess.run(
        [sys.executable, "-m", "qgst.cli", "two-qubit", str(run),
         "--config", "configs/two-qubit/smoke.json", "--device", "cpu"],
        capture_output=True, text=True, check=False,
    )
    assert rejected.returncode == 1
    assert "compute stages require CUDA" in rejected.stderr
    assert not run.exists()


def test_failed_rerun_invalidates_previous_evaluation(tmp_path):
    with open_run(tmp_path, experiment=TWO_QUBIT, initialize=True) as run:
        with run.stage("train") as outputs:
            checkpoint = tmp_path / "checkpoint.json"
            write_json(checkpoint, {"weights": [1]})
            outputs.append(checkpoint)
        with run.stage("evaluate", requires=("train",)) as outputs:
            result = tmp_path / "result.json"
            write_json(result, {"score": 1})
            outputs.append(result)
        with pytest.raises(RuntimeError, match="interrupted"):
            with run.stage("train"):
                raise RuntimeError("interrupted")

    with open_run(tmp_path, experiment=TWO_QUBIT) as run, pytest.raises(ValueError, match="incomplete"):
        run.require("evaluate")
