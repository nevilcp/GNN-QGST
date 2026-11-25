"""Command-line entry points for the reproducible experiments."""

import argparse
from pathlib import Path

import torch

from qgst.run import SINGLE_QUBIT, TWO_QUBIT
from qgst.runtime import require_cuda

EXPERIMENTS = {"single-qubit": SINGLE_QUBIT, "two-qubit": TWO_QUBIT}
STAGES = ("generate", "train", "evaluate", "scale", "plot")


def main():
    """Dispatch the selected experiment stage and set the compute device."""
    parser = argparse.ArgumentParser(prog="qgst")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("run", *EXPERIMENTS, *STAGES):
        command = commands.add_parser(name)
        command.add_argument("directory", type=Path)
        if name in ("run", "generate", *EXPERIMENTS):
            command.add_argument("--config", type=Path, required=True)
        if name in ("run", "generate"):
            command.add_argument("--experiment", choices=EXPERIMENTS, default="two-qubit")
        if name not in ("generate", "plot"):
            command.add_argument("--device", default="cuda", help="CUDA device, such as cuda or cuda:0")
        if name != "generate":
            command.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if args.command != "generate":
        if args.threads < 1:
            parser.error("--threads must be positive")
        torch.set_num_threads(args.threads)
    try:
        device = require_cuda(args.device) if hasattr(args, "device") else None
        dispatch(args, device)
    except (OSError, ValueError) as error:
        parser.exit(1, f"qgst: {error}\n")
    print(args.directory.resolve())


def dispatch(args, device):
    """Run the requested stages in pipeline order."""
    from qgst.experiment import create_run, run_stage

    experiment = EXPERIMENTS.get(args.command)
    if args.command in ("run", "generate"):
        experiment = EXPERIMENTS[args.experiment]
    stages = STAGES if args.command == "run" or args.command in EXPERIMENTS else (args.command,)
    for stage in stages:
        if stage == "generate":
            create_run(args.config, args.directory, experiment)
        elif stage == "plot":
            from qgst.plotting.report import plot

            plot(args.directory)
        else:
            run_stage(stage, args.directory, device)


if __name__ == "__main__":
    main()
