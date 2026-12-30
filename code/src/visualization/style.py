"""Shared publication figure typography, palette and export helpers."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

from config import PUBLICATION_STYLE as STYLE
from src.features.combine.stages import sha256_file

INK, MUTED, GRID = STYLE["ink"], STYLE["muted"], STYLE["grid"]
PAPER, PANEL = STYLE["paper"], STYLE["panel"]
TEAL, BRICK, SLATE = STYLE["teal"], STYLE["brick"], STYLE["slate"]
BLUE, GOLD = STYLE["blue"], STYLE["gold"]


def publication_context():
    return plt.rc_context({
        "font.family": STYLE["font_family"], "font.size": 10.5,
        "axes.labelcolor": INK, "text.color": INK, "axes.edgecolor": GRID,
        "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlesize": 12,
        "axes.labelsize": 11, "xtick.labelsize": 9, "ytick.labelsize": 9,
        "figure.facecolor": PAPER, "axes.facecolor": PAPER,
        "savefig.facecolor": PAPER, "pdf.fonttype": 42,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.titleweight": "bold", "axes.grid": False,
    })


def heading(fig, figure_id, title, subtitle):
    fig.text(.055, .965, figure_id, va="top", color=TEAL,
             fontsize=10, fontweight="bold")
    fig.text(.055, .922, title, va="top", fontsize=20, fontweight="bold")
    fig.text(.055, .854, subtitle, va="top", fontsize=10.2, color=MUTED)


def footer(fig, lines):
    fig.text(.055, .035, "\n".join(lines), va="bottom", fontsize=8.5,
             color=MUTED, linespacing=1.45)


def clean_axes(ax):
    ax.set_axisbelow(True)
    ax.grid(True, color=GRID, lw=.65)
    ax.tick_params(length=0, pad=5)
    ax.spines[["top", "right"]].set_visible(False)


def pressure_cmap():
    return LinearSegmentedColormap.from_list("pressure", STYLE["pressure_scale"])


def export_figure(fig, folder, stem):
    """Use deterministic filename and fixed page size. Export raster and vector."""
    folder = Path(folder)
    outputs = {}
    try:
        for ext in ("png", "pdf"):
            name = f"{stem}.{ext}"
            path = folder / name
            if folder.is_symlink() or path.is_symlink():
                raise ValueError(f"Unsafe publication output path: {path}")
            fig.savefig(path, dpi=STYLE["dpi"], facecolor=PAPER)
            outputs[name] = sha256_file(path)
    finally:
        plt.close(fig)
    return outputs
