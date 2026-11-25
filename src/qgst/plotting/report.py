"""Render recorded single-qubit and two-qubit experiment outputs."""

from pathlib import Path
from tempfile import TemporaryDirectory

from qgst.artifacts import read_json
from qgst.plotting.benchmarks import plot_benchmarks
from qgst.plotting.style import plt
from qgst.run import SINGLE_QUBIT, TWO_QUBIT, open_run


@plt.style.context("default")
def plot(run):
    """Render the figures supported by a saved benchmark."""
    with open_run(run) as saved:
        scaling = saved.has_stage("scale") or (not saved.managed and (run / "scaling.json").is_file())
        requires = ("evaluate", "scale") if scaling else ("evaluate",)
        with saved.stage("plot", requires=requires) as outputs, TemporaryDirectory(dir=run) as temporary:
            rendered = Path(temporary)
            benchmark = read_json(run / "benchmark.json")
            experiment = saved.experiment or benchmark.get("experiment", TWO_QUBIT)
            plot_benchmarks(rendered, benchmark["summary"])
            _plot_diagnostics(run, rendered, benchmark, experiment, scaling=scaling)

            output = run / "figures"
            output.mkdir(exist_ok=True)
            for figure in sorted(rendered.glob("*.png")):
                outputs.append(figure.replace(output / figure.name))


def _plot_diagnostics(run, output, benchmark, experiment, *, scaling):
    from qgst.plotting.diagnostics import plot_diagnostics

    diagnostics_path = run / "diagnostics.json"
    if diagnostics_path.is_file() or experiment == SINGLE_QUBIT:
        diagnostics = read_json(diagnostics_path)
        if diagnostics.get("schema") != 1:
            raise ValueError(f"Unsupported report diagnostics: {diagnostics_path}")
    else:
        # Reconstruct diagnostics for older two-qubit runs from their datasets and predictions
        from qgst.diagnostics import report_diagnostics
        from qgst.scenario import get_scenario

        diagnostics = report_diagnostics(run, read_json(run / "dataset.json"), benchmark["summary"],
                                         get_scenario(experiment))
    scaling_rows = read_json(run / "scaling.json")["rows"] if scaling else []
    plot_diagnostics(run, output, benchmark["summary"], diagnostics, scaling_rows,
                     qubits=1 if experiment == SINGLE_QUBIT else 2)
