"""Shared matplotlib style for every figure in logun/extra.

Import this module (``import plot_style as ps``) instead of setting local
rcParams, colors or sizes. Every generator script uses the same figure size,
dpi, fonts, grid/spine/tick/title/legend conventions and palette.

Palette: Okabe-Ito, colorblind-safe. Gate plots use one fixed color, line
style and marker per quality gate; model-level curves use solid for train and
dashed for eval.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

# --- canvas ---------------------------------------------------------------
DPI = 160
SINGLE = (10, 7)          # single-panel figures -> 1600 x 1120 px
DOUBLE = (14, 7)          # two-panel figures  -> 2240 x 1120 px

# --- typography -----------------------------------------------------------
FONT = "DejaVu Sans"
TITLE_SIZE = 13
LABEL_SIZE = 11
TICK_SIZE = 9
LEGEND_SIZE = 9
ANNOT_SIZE = 8

# --- grid / spines --------------------------------------------------------
GRID_ALPHA = 0.3
HIDDEN_SPINES = ("top", "right")

# --- Okabe-Ito palette (colorblind-safe) ----------------------------------
OKABE_ITO = {
    "blue": "#0072B2",
    "vermillion": "#D55E00",
    "green": "#009E73",
    "orange": "#E69F00",
    "purple": "#CC79A7",
    "sky": "#56B4E9",
    "yellow": "#F0E442",
    "black": "#000000",
}

# --- one fixed style per quality gate (color + line style + marker) ------
GATE_ORDER = ["q>=0.5", "q>=0.6", "q>=0.7", "q>=0.8"]
GATE_COLORS = {
    "q>=0.5": OKABE_ITO["blue"],
    "q>=0.6": OKABE_ITO["green"],
    "q>=0.7": OKABE_ITO["vermillion"],
    "q>=0.8": OKABE_ITO["purple"],
}
GATE_STYLES = {
    "q>=0.5": ("-", "o"),
    "q>=0.6": ("--", "s"),
    "q>=0.7": ("-.", "^"),
    "q>=0.8": (":", "D"),
}

# --- model identity colors (two-model figures) ---------------------------
MODEL_COLORS = {
    "Logun": OKABE_ITO["blue"],
    "NorBERTo": OKABE_ITO["vermillion"],
}

# --- one color per lineage ------------------------------------------------
LINEAGE_COLORS = {
    "Logun-base": MODEL_COLORS["Logun"],
    "NorBERTo-base": MODEL_COLORS["NorBERTo"],
    "Logun-large": MODEL_COLORS["Logun"],
    "NorBERTo-large": MODEL_COLORS["NorBERTo"],
    "DAPT-base": OKABE_ITO["black"],
    "DAPT-large": MODEL_COLORS["Logun"],
}

# --- generic semantic colors (non-lineage figures) -----------------------
INK = OKABE_ITO["blue"]
INK_TEXT = OKABE_ITO["black"]
TEXT = OKABE_ITO["black"]
AXIS = "#222222"
NEUTRAL = "#555555"
LIGHT = "#bbbbbb"
PAPER = "#9aa0a6"
WHITE = "#ffffff"
KEEP = OKABE_ITO["green"]
DROP = OKABE_ITO["vermillion"]
LOAD_FAIL = OKABE_ITO["black"]

# --- Sankey palette (plotly_sankey.py) ------------------------------------
SANKEY_BLUE = "rgba(0, 114, 178, 0.55)"
SANKEY_GREEN = "rgba(0, 158, 115, 0.55)"
SANKEY_AMBER = "rgba(230, 159, 0, 0.55)"
SANKEY_GREY = "rgba(85, 85, 85, 0.45)"
SANKEY_RED = "rgba(213, 94, 0, 0.45)"
TRANSPARENT = "rgba(0,0,0,0)"
SANKEY_SIZE = (1400, 700)
SANKEY_TITLE_SIZE = 24
SANKEY_FONT_SIZE = 18

plt.rcParams.update({
    "font.family": FONT,
    "font.size": TICK_SIZE,
    "axes.titlesize": TITLE_SIZE,
    "axes.labelsize": LABEL_SIZE,
    "xtick.labelsize": TICK_SIZE,
    "ytick.labelsize": TICK_SIZE,
    "legend.fontsize": LEGEND_SIZE,
    "legend.frameon": False,
    "axes.grid": True,
    "grid.alpha": GRID_ALPHA,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": AXIS,
    "text.color": TEXT,
    "axes.labelcolor": AXIS,
    "xtick.color": AXIS,
    "ytick.color": AXIS,
    "lines.linewidth": 2.0,
    "lines.markersize": 4,
    "figure.figsize": SINGLE,
    "figure.dpi": DPI,
    "savefig.dpi": DPI,
})


def newFigure(nPanels: int = 1):
    """Return (fig, axes) with the shared size; axes is always a list."""
    size = DOUBLE if nPanels > 1 else SINGLE
    fig, axes = plt.subplots(1, nPanels, figsize=size)
    return fig, list(axes) if nPanels > 1 else [axes]


def style(ax, title: str | None = None, xlabel: str | None = None,
          ylabel: str | None = None) -> None:
    """Apply the shared axes conventions."""
    ax.grid(True, alpha=GRID_ALPHA)
    for spine in HIDDEN_SPINES:
        ax.spines[spine].set_visible(False)
    if title:
        ax.set_title(title)
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)


def save(fig, path, rect=None) -> None:
    """Tighten and save at the shared dpi (keeps figsize * dpi pixels)."""
    if rect is None:
        fig.tight_layout()
    else:
        fig.tight_layout(rect=rect)
    fig.savefig(path, dpi=DPI)


def variant(color: str, i: int, n: int) -> tuple:
    """A same-hue shade of ``color`` for run i of n (0 = base color)."""
    base = mcolors.to_rgb(color)
    t = 0.0 if n <= 1 else 0.55 * i / (n - 1)
    return tuple(c + (1 - c) * t for c in base)


def roll(xs: list, w: int) -> list:
    """Rolling mean over a window of w."""
    return [sum(xs[max(0, i - w + 1):i + 1]) / len(xs[max(0, i - w + 1):i + 1])
            for i in range(len(xs))]


def star(ax, x, y, color, size: int = 15) -> None:
    ax.plot(x, y, marker="*", markersize=size, color=color,
            markeredgecolor=TEXT, markeredgewidth=0.7,
            linestyle="None", zorder=5)


def lossPanel(ax, epochs, losses, color, label: str | None = None,
              smooth: int = 0, evalEpochs=None, evalLosses=None,
              evalLabel: str | None = None, title: str | None = None,
              ylabel: str = "Loss", linestyle: str = "-",
              marker: str = "o", evalLinestyle: str = "--",
              evalMarker: str = "s") -> None:
    """Train (raw + optional rolling mean) and eval loss versus epochs."""
    ax.plot(epochs, losses, marker=marker, markersize=2, linestyle="None",
            alpha=0.2, color=color)
    if smooth:
        ax.plot(epochs, roll(list(losses), smooth), linewidth=2.0,
                linestyle=linestyle, marker=marker, color=color, label=label)
    else:
        ax.plot(epochs, losses, linewidth=2.0, linestyle=linestyle,
                marker=marker, color=color, label=label)
    if evalEpochs:
        ax.plot(evalEpochs, evalLosses, marker=evalMarker, markersize=5,
                linestyle=evalLinestyle, linewidth=2.0, color=color,
                label=evalLabel or "eval")
    style(ax, title=title, xlabel="Epochs", ylabel=ylabel)


def f1Panel(ax, steps, f1s, color, label: str | None = None,
            title: str | None = None, annotateBest: bool = False,
            linestyle: str = "-", marker: str = "o") -> None:
    """Eval macro-F1 versus optimizer steps, optional best star + note."""
    ax.plot(steps, f1s, marker=marker, markersize=4, linewidth=2.0,
            linestyle=linestyle, color=color, label=label)
    if annotateBest:
        best = max(zip(steps, f1s), key=lambda pair: pair[1])
        star(ax, best[0], best[1], color)
        ax.annotate(f"best {best[1]:.4f}\nstep {best[0]}", best,
                    textcoords="offset points", xytext=(-80, -34),
                    fontsize=ANNOT_SIZE)
    style(ax, title=title, xlabel="Optimizer steps", ylabel="Eval macro-F1")
