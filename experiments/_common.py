"""Shared plotting / IO helpers for experiment scripts."""

from __future__ import annotations

import json
import os

import matplotlib

matplotlib.use("Agg")  # headless
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")
os.makedirs(RESULTS, exist_ok=True)

# colour scheme
C_SEM = "#2563eb"      # semantic / proposed
C_NAIVE = "#dc2626"    # naive baseline
C_CENTRAL = "#6b7280"  # centralized baseline
C_DECENTRAL = "#059669"  # decentralized
C_ACCENT = "#d97706"


def style() -> None:
    plt.rcParams.update({
        "figure.dpi": 120,
        "savefig.dpi": 120,
        "font.size": 11,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.autolayout": True,
    })


def save_fig(fig, name: str) -> str:
    path = os.path.join(RESULTS, name)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {path}")
    return path


def save_json(obj, name: str) -> str:
    path = os.path.join(RESULTS, name)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=str)
    print(f"  wrote {path}")
    return path
