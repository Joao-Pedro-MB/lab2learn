"""Publication-grade Matplotlib theme shared across notebooks and README showcase figures."""

from __future__ import annotations

import matplotlib.pyplot as plt

PALETTE = {
    "blue": "#2563EB",
    "teal": "#0D9488",
    "amber": "#D97706",
    "violet": "#7C3AED",
    "rose": "#E11D48",
    "slate": "#334155",
    "muted": "#64748B",
    "bg": "#FFFFFF",
    "grid": "#E2E8F0",
}


def apply_style() -> None:
    """Configure crisp, legible typography and clean axes for inline notebook & README plots."""
    plt.rcParams.update(
        {
            "figure.facecolor": PALETTE["bg"],
            "axes.facecolor": PALETTE["bg"],
            "axes.edgecolor": "#CBD5E1",
            "axes.grid": True,
            "grid.color": PALETTE["grid"],
            "grid.linestyle": "--",
            "grid.alpha": 0.75,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "font.size": 10.5,
            "axes.titlesize": 12.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "legend.frameon": True,
            "legend.facecolor": "#F8FAFC",
            "legend.edgecolor": "#E2E8F0",
            "savefig.dpi": 150,
            "savefig.bbox": "tight",
        }
    )
