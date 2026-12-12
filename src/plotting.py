from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt

SERIES = ["#257de0", "#f47230", "#00b894"]
INK = "#1f1f1f"
INK_2 = "#6b6b6b"
GRID = "#e8e8e8"
LABEL_COLORS = {"negative": SERIES[0], "neutral": SERIES[1], "positive": SERIES[2]}
LANG_COLORS = {"Hin": SERIES[0], "Eng": SERIES[1], "O": SERIES[2]}


def setup() -> None:
    plt.rcParams.update({
        "figure.dpi": 110,
        "savefig.dpi": 150,
        "font.size": 10,
        "axes.edgecolor": INK_2,
        "axes.labelcolor": INK,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.titlecolor": INK,
        "axes.titlelocation": "left",
        "xtick.color": INK_2,
        "ytick.color": INK_2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "axes.axisbelow": True,
        "legend.frameon": False,
    })


def bar_labels(ax, container, fmt: str = "{:,.0f}", **kw) -> None:
    ax.bar_label(container, labels=[fmt.format(v) for v in container.datavalues],
                 padding=2, fontsize=8.5, color=INK, **kw)


def save(fig, name: str, results_dir: Path) -> Path:
    out = Path(results_dir) / "figures"
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{name}.png"
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    return path
