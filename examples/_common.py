"""Shared helpers for the example scripts (figure paths and a common style)."""

from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")  # headless: render straight to files, no display needed

import matplotlib.pyplot as plt  # noqa: E402

FIGURES_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "figures")


def figure_path(name):
    """Return an absolute path inside the repo's ``figures/`` directory."""
    os.makedirs(FIGURES_DIR, exist_ok=True)
    return os.path.join(FIGURES_DIR, name)


def use_dark_style():
    """A restrained dark theme that suits phase-space and trajectory plots."""
    plt.rcParams.update(
        {
            "figure.facecolor": "#0e1116",
            "axes.facecolor": "#0e1116",
            "savefig.facecolor": "#0e1116",
            "text.color": "#dfe3e8",
            "axes.labelcolor": "#dfe3e8",
            "axes.edgecolor": "#3a3f47",
            "xtick.color": "#9aa0a6",
            "ytick.color": "#9aa0a6",
            "axes.titlecolor": "#f0f2f4",
            "font.size": 11,
        }
    )
