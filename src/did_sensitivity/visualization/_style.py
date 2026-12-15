"""Shared figure style: palette roles, rc context and deterministic saving.

Colors are the validated reference categorical palette (fixed slot order) with
single-hue blue steps for the nested interval encoding; chrome/ink roles follow
the same reference. Series identity is always doubled by a legend or marker
shape, never color alone.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl

# Ink / chrome roles.
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"

# Categorical slot 1 (blue): the conditional parallel-trends line of the
# example notebook.
SENS_COLOR = "#2a78d6"

# Single-hue blue steps for the nested bounds encoding (light bar = identified
# set, dark whisker = sensitivity CI) and the truth-overlay accent.
BAND_COLOR = "#9ec5f4"
CI_COLOR = "#184f95"
TRUTH_COLOR = "#e34948"

_RC = {
    "font.size": 9.0,
    "axes.titlesize": 9.0,
    "axes.labelsize": 9.0,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "legend.fontsize": 8.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": AXIS,
    "axes.linewidth": 0.8,
    "axes.labelcolor": INK_SECONDARY,
    "axes.titlecolor": INK_SECONDARY,
    "text.color": INK,
    "xtick.color": AXIS,
    "ytick.color": AXIS,
    "xtick.labelcolor": INK_SECONDARY,
    "ytick.labelcolor": INK_SECONDARY,
    "axes.grid": True,
    "axes.grid.axis": "y",
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "legend.frameon": False,
    "figure.constrained_layout.use": True,
}


def style_context():
    """rc context all figure construction runs inside (styles bind at creation)."""
    return mpl.rc_context(_RC)


def save_figure(fig, stem: Path | str) -> list[Path]:
    """Write ``<stem>.pdf`` with reproducible bytes.

    The PDF strips the volatile ``CreationDate`` so reruns are byte-identical.
    """
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    # Append (not with_suffix): stems may contain dots, e.g. "..._gamma-5.5".
    pdf = stem.parent / f"{stem.name}.pdf"
    fig.savefig(pdf, metadata={"CreationDate": None})
    return [pdf]
