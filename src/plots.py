"""One visual style for every figure. Colour means the same thing in all of them."""
import sys

import matplotlib

if "ipykernel" not in sys.modules:  # keep inline plots in the notebook, save-only elsewhere
    matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.config import FIGURE_DIR

# Colour-blind-checked palette. The two hospitals always get the same two colours.
INTERNAL = "#2a78d6"  # blue
EXTERNAL = "#eb6834"  # orange
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]
MUTED = "#8a8984"
INK = "#0b0b0b"
INK_2 = "#52514e"
GRID = "#e6e5e1"
SURFACE = "#fcfcfb"

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK_2, "axes.titlecolor": INK,
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.labelsize": 9.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "xtick.color": INK_2, "ytick.color": INK_2, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
    "legend.frameon": False, "legend.fontsize": 8.5, "lines.linewidth": 2,
    "font.size": 9.5, "figure.dpi": 110,
})


def save(fig, name: str):
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE_DIR / f"{name}.png", dpi=160, bbox_inches="tight")
    if "ipykernel" not in sys.modules:
        plt.close(fig)
    return fig
