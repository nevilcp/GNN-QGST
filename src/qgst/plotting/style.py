"""Matplotlib styles, labels, and export settings for experiment figures."""

import matplotlib

from qgst.config import BASE_MODELS
from qgst.config import comparison_models as comparison_models

matplotlib.use("Agg")
from matplotlib import pyplot as plt

WHITEGRID = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans", "Liberation Sans", "sans-serif"],
    "font.size": 12,
    "axes.labelsize": 12,
    "axes.titlesize": 12,
    "axes.axisbelow": True,
    "axes.edgecolor": "#cccccc",
    "axes.grid": True,
    "axes.labelcolor": "#262626",
    "axes.linewidth": 1.25,
    "grid.color": "#cccccc",
    "grid.linewidth": 1,
    "legend.fontsize": 11,
    "lines.linewidth": 1.5,
    "text.color": "#262626",
    "xtick.bottom": False,
    "xtick.color": "#262626",
    "xtick.labelsize": 11,
    "ytick.left": False,
    "ytick.color": "#262626",
    "ytick.labelsize": 11,
    "patch.force_edgecolor": True,
    "patch.edgecolor": "white",
}
ABLATIONS = ("gnn", "no_adaln", "no_spatial", "no_curriculum")
MODELS = BASE_MODELS
LABELS = {
    "gnn": "GNN", "transformer": "Transformer", "no_adaln": "No AdaLN",
    "no_spatial": "No Spatial Edges", "no_curriculum": "No Curriculum",
}
COLORS = {
    "gnn": "blue", "transformer": "red", "no_adaln": "orange",
    "no_spatial": "purple", "no_curriculum": "red",
}
MUTED = {"gnn": "#4878d0", "transformer": "#d65f5f", "no_curriculum": "#d65f5f",
         "no_adaln": "#ee854a", "no_spatial": "#956cb4"}
GATE_LABELS = ("I", "X₀", "Y₀", "X₁", "Y₁", "CPHASE")
PARAMETER_LABELS = (
    "X-Gate Over-rotational Error", "X-Gate Depolarizing Error",
    "Y-Gate Over-rotational Error", "Y-Gate Depolarizing Error",
    "CPHASE Over-rotational Error", "CPHASE Depolarizing Error",
)


def save(fig, output, name, *, tight=False):
    """Save the figure as a 300 DPI PNG and close it."""
    if tight:
        fig.tight_layout()
    fig.savefig(output / f"{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
