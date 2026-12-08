"""Shared matplotlib style for every figure in logun/extra.

Import this module (``import plot_style as ps``) instead of setting local
rcParams, colors or sizes. Every generator script uses the same figure size,
dpi, fonts, grid/spine/tick/title/legend conventions and palette.

Paper mode (``PAPER = True``) uses the mansa-team brand palette (forest, ink,
paper background, mist, lime, night, accent) at publication sizes; the old
screen constants stay available behind ``PAPER = False``. Gate plots use one
fixed color, line style and marker per quality gate.

Font: the bundled OFL faces in fonts/ (Instrument Sans for text, Newsreader
for annotations), registered with matplotlib.font_manager.addfont; DejaVu is
the fallback only when the files are missing.
"""
import glob
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib import font_manager

# --- bundled typefaces (OFL) ----------------------------------------------
FONT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fonts")
for _fontPath in sorted(glob.glob(os.path.join(FONT_DIR, "*.ttf"))):
    try:
        font_manager.fontManager.addfont(_fontPath)
    except Exception:
        pass

# --- mansa-team brand tokens (https://github.com/mansa-team/mansa-website) --
FOREST = "#183D31"      # primary text / Logun
INK_SECOND = "#52685C"  # secondary text / neutral
PAPER_BG = "#F4F5F0"     # paper background
MIST = "#D9DFD1"
LIME = "#DCE792"
NIGHT = "#101E19"
ACCENT = "#D4EB87"


def _hasFont(name: str) -> bool:
    return any(f.name == name for f in font_manager.fontManager.ttflist)


# Paper mode on/off. True = publication figures with the mansa palette.
PAPER = True

if PAPER:
    # --- canvas (exact pixels: inches * dpi) ------------------------------
    DPI = 160                       # 10x7 in -> 1600x1120 px
    SINGLE = (10, 7)                # single-panel -> 1600 x 1120 px
    DOUBLE = (14, 7)                # multi-panel  -> 2240 x 1120 px

    # --- typography (fixed absolute points, identical on every canvas) ----
    FONT = "Instrument Sans" if _hasFont("Instrument Sans") else "DejaVu Sans"
    ANNOT_FONT = ("Newsreader" if _hasFont("Newsreader") else "DejaVu Serif")
    SHARED_TITLE_SIZE = 20
    TITLE_SIZE = 15          # panel title
    LABEL_SIZE = 17          # axis label
    TICK_SIZE = 15
    LEGEND_SIZE = 14
    ANNOT_SIZE = 14

    # --- grid / spines ----------------------------------------------------
    GRID_ALPHA = 0.6
    HIDDEN_SPINES = ("top", "right")
    HAIRLINE = 0.6
    STROKE = 0.8
    TICK_LEN = 3.5
    LINE_W = 1.5
    MARKER_SIZE = 4.2
    STAR_SIZE = MARKER_SIZE * 2.4
    MARKER_SMALL = 25
    MARKER_MEDIUM = 50
    MARKER_LARGE = 70
    MARKER_FAIL = 60
    THIN_W = 0.6
    FIT_W = 1.5
    STEP_W = 2.0
    ENVELOPE_ALPHA = 0.15
    BAR_WIDTH = 0.62
    # Fixed layout fractions: axes fill the space above the legend band.
    LEFT_MARGIN = 0.09
    RIGHT_MARGIN = 0.98
    TOP_MARGIN = 0.88
    BOTTOM_GAP = 0.06
    LEGEND_GAP = 0.012
    WSPACE = 0.26

    # --- semantic colors --------------------------------------------------
    TEXT = FOREST
    INK_TEXT = FOREST
    SECONDARY = INK_SECOND
    AXIS = "#496652"
    GRID = "#CDD6CC"
    FIG_BG = PAPER_BG
    NEUTRAL = INK_SECOND
    LIGHT = "#7D8F83"
    WHITE = "#ffffff"
    KEEP = "#4F7F3A"
    DROP = "#A8673F"
    DAPT = "#6F8F4E"
    LOAD_FAIL = NIGHT
    PAPER_GREY = INK_SECOND

    # --- gate ramp (fixed order), hue-separated so any pair is distinguishable
    GATE_COLORS = {
        "q>=0.5": "#183D31",   # forest
        "q>=0.6": "#4E6E7A",   # slate
        "q>=0.7": "#A8673F",   # clay
        "q>=0.8": "#7C9522",   # olive
    }

    # --- model identity colors -------------------------------------------
    MODEL_COLORS = {
        "Logun": FOREST,
        "NorBERTo": "#4E6E7A",       # inferred slate extension
    }

    OKABE_ITO = {
        "blue": FOREST, "vermillion": DROP, "green": KEEP, "orange": DAPT,
        "purple": "#4E6E7A", "sky": LIGHT, "yellow": LIME, "black": NIGHT,
    }
else:
    # --- canvas -----------------------------------------------------------
    DPI = 160
    SINGLE = (10, 7)                 # single-panel -> 1600 x 1120 px
    DOUBLE = (14, 7)                 # two-panel   -> 2240 x 1120 px

    # --- typography -------------------------------------------------------
    SCALE = 1.0
    FONT = "DejaVu Sans"
    ANNOT_FONT = "DejaVu Serif"
    TITLE_SIZE = 13
    LABEL_SIZE = 11
    TICK_SIZE = 9
    LEGEND_SIZE = 9
    ANNOT_SIZE = 8

    # --- grid / spines ----------------------------------------------------
    GRID_ALPHA = 0.3
    HIDDEN_SPINES = ("top", "right")
    HAIRLINE = 0.4
    STROKE = 1.0
    TICK_LEN = 3.5
    LINE_W = 2.0
    MARKER_SIZE = 4
    BAR_WIDTH = 0.8

    TEXT = "#000000"
    INK_TEXT = "#000000"
    SECONDARY = "#555555"
    AXIS = "#222222"
    GRID = "#bbbbbb"
    FIG_BG = "#ffffff"
    NEUTRAL = "#555555"
    LIGHT = "#bbbbbb"
    WHITE = "#ffffff"
    KEEP = "#009E73"
    DROP = "#D55E00"
    DAPT = "#000000"
    LOAD_FAIL = "#000000"
    PAPER_GREY = "#9aa0a6"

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

    GATE_COLORS = {
        "q>=0.5": OKABE_ITO["blue"],
        "q>=0.6": OKABE_ITO["green"],
        "q>=0.7": OKABE_ITO["vermillion"],
        "q>=0.8": OKABE_ITO["purple"],
    }

    MODEL_COLORS = {
        "Logun": OKABE_ITO["blue"],
        "NorBERTo": OKABE_ITO["vermillion"],
    }

# --- one fixed style per quality gate (color + line style + marker) ------
GATE_ORDER = ["q>=0.5", "q>=0.6", "q>=0.7", "q>=0.8"]
GATE_STYLES = {
    "q>=0.5": ("-", "o"),
    "q>=0.6": ("--", "s"),
    "q>=0.7": ("-.", "^"),
    "q>=0.8": (":", "D"),
}

# --- identity layer -------------------------------------------------------
# Fixed marker cycle per series; odd indices are drawn open (facecolor none).
MARKER_CYCLE = ["o", "s", "^", "D", "v", "P", "X", "*"]


def marker(i: int) -> str:
    """Marker for series i from the fixed cycle."""
    return MARKER_CYCLE[i % len(MARKER_CYCLE)]


def msize(scale: float = 1.0) -> float:
    """Line-marker size from the shared MARKER_SIZE."""
    return MARKER_SIZE * scale


def markerStyle(i: int) -> dict:
    """Marker kwargs for series i, alternating filled / open variants."""
    kw = {"marker": marker(i)}
    if i % 2:
        kw["markerfacecolor"] = "none"
    return kw


def caps(text: str) -> str:
    """Small-caps stand-in: uppercase."""
    return text.upper()


def spaced(text: str) -> str:
    """Letterspaced uppercase for section labels."""
    return "\u2009".join(text.upper())


def sectionLabel(ax, text: str, x: float = 0.0, y: float = 1.02) -> None:
    """Short panel title above the axes."""
    ax.text(x, y, spaced(text), transform=ax.transAxes, ha="left", va="bottom",
            fontsize=TITLE_SIZE, color=INK_SECOND)


def sharedTitle(fig, text: str, y: float = 0.99) -> None:
    """One short figure title, clearly above the panel titles."""
    fig.text(0.5, y, spaced(text), ha="center", va="top",
             fontsize=SHARED_TITLE_SIZE, color=TEXT)


TITLE_MODELS = ("LOGUN-BASE", "LOGUN-LARGE", "NORBERTO-BASE",
                "NORBERTO-LARGE")
TITLE_TOPICS = ("FINANCIAL PHRASEBANK", "AUTORESEARCH", "SFT")
TITLE_PREFIXES = TITLE_MODELS + TITLE_TOPICS
TITLE_RE = re.compile(
    r"^[A-Z0-9][A-Z0-9 /&+.,-]*(?: \u00b7 [A-Z0-9][A-Z0-9 /&+.,-]*)?$")


APPROVED_AXIS_LABELS = frozenset({
    "EPOCHS", "STEPS", "LOSS", "MACRO-F1", "TRAIN ROWS",
    "THROUGHPUT (TOK/S)", "EXPERIMENTS", "SHARE", "PERPLEXITY",
    "MASKED ACCURACY",
})


def titlePrefix(text: str) -> str | None:
    """The approved model or topic a title starts with, if any."""
    for prefix in sorted(TITLE_PREFIXES, key=len, reverse=True):
        if text == prefix or text.startswith(prefix + " ") \
                or text.startswith(prefix + " \u00b7 "):
            return prefix
    return None


def figureTitle(target, text: str, center: bool = True) -> None:
    """Set and validate the one in-figure title: MODEL · METRIC, uppercase."""
    if not TITLE_RE.match(text) or titlePrefix(text) is None:
        raise ValueError(f"figure title {text!r} must name an approved model "
                         "or topic, then its metric")
    fig = target.figure if hasattr(target, "figure") else target
    fig._figureTitle = text
    if center:
        sharedTitle(fig, text)
    else:
        sectionLabel(fig.axes[0], text)


def annot(ax, text: str, xy, xytext=(6, 4), color=None, size: float | None = None,
          boxed: bool = True, textcoords: str = "offset points", **kw) -> None:
    """Editorial accent annotation (serif italic), paper-boxed by default."""
    bbox = kw.pop("bbox", None)
    if bbox is None and boxed:
        bbox = {"boxstyle": "round,pad=0.25", "facecolor": FIG_BG,
                "edgecolor": "none"}
    ax.annotate(text, xy, textcoords=textcoords, xytext=xytext,
                fontsize=size if size is not None else ANNOT_SIZE,
                color=color or TEXT, bbox=bbox,
                fontfamily=ANNOT_FONT, fontstyle="italic", **kw)


def annotBest(ax, x, y, text: str, color=None, mode: str = "best") -> None:
    """Boxed annotation placed in the quadrant away from the curve.

    ``mode``: ``"minimum"`` (loss minimum -> upper right), ``"best"``
    (F1 peak -> lower right when there is headroom) or ``"descending"``
    (falling curve -> upper left).  Offsets flip at the axes edges.
    """
    ax.autoscale_view()
    xf, yf = ax.transAxes.inverted().transform(ax.transData.transform((x, y)))
    if mode == "minimum":
        # Loss falls left-to-right; the upper-right quadrant is free.
        annot(ax, text, (x, y), xytext=(0.98, 0.97), ha="right", va="top",
              color=color, textcoords="axes fraction")
        return
    if mode == "best":
        # F1 rises to its peak: park the note in the opposite lower corner
        # when the peak is late, otherwise in the upper-left.
        if xf > 0.55:
            annot(ax, text, (x, y), xytext=(0.98, 0.04), ha="right",
                  va="bottom", color=color, textcoords="axes fraction")
        else:
            annot(ax, text, (x, y), xytext=(0.02, 0.96), ha="left",
                  va="top", color=color, textcoords="axes fraction")
        return
    if mode == "descending":
        ha, va = "right", "bottom"
    elif mode == "minimum":
        ha, va = "left", "bottom"
    else:
        ha, va = "left", ("top" if yf < 0.7 else "bottom")
    if ha == "left" and xf > 0.7:
        ha = "right"
    elif ha == "right" and xf < 0.3:
        ha = "left"
    if va == "bottom" and yf > 0.75:
        va = "top"
    elif va == "top" and yf < 0.2:
        va = "bottom"
    dx = -16 if ha == "right" else 16
    dy = -20 if va == "top" else 20
    annot(ax, text, (x, y), xytext=(dx, dy), ha=ha, va=va, color=color)


def bar(ax, x, height, color=None, width: float | None = None, **kw):
    """Thin bar: forest hairline edge, mist fill when no color is given."""
    return ax.bar(x, height, width=width or BAR_WIDTH, color=color or MIST,
                  edgecolor=FOREST, linewidth=STROKE, **kw)


def barh(ax, y, width, color=None, height: float | None = None, **kw):
    """Thin horizontal bar: forest hairline edge."""
    return ax.barh(y, width, height=height or BAR_WIDTH, color=color or MIST,
                   edgecolor=FOREST, linewidth=STROKE, **kw)

# --- one color per lineage ------------------------------------------------
LINEAGE_COLORS = {
    "Logun-base": MODEL_COLORS["Logun"],
    "NorBERTo-base": MODEL_COLORS["NorBERTo"],
    "Logun-large": MODEL_COLORS["Logun"],
    "NorBERTo-large": MODEL_COLORS["NorBERTo"],
    "DAPT-base": DAPT,
    "DAPT-large": DAPT,
}

# --- generic semantic colors (non-lineage figures) -----------------------
MAIN = MODEL_COLORS["Logun"]
INK = MAIN          # main-stream color (kept for plotly_sankey/split_plots)
PAPER = LIGHT       # muted grey (kept for plotly_sankey)

# --- Sankey palette (plotly_sankey.py; unchanged figures) -----------------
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
    "axes.grid.axis": "y",
    "grid.alpha": GRID_ALPHA,
    "grid.color": GRID,
    "grid.linewidth": HAIRLINE,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.spines.bottom": True,
    "axes.spines.left": True,
    "axes.linewidth": STROKE,
    "axes.edgecolor": AXIS,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.size": TICK_LEN,
    "ytick.major.size": TICK_LEN,
    "xtick.major.width": STROKE,
    "ytick.major.width": STROKE,
    "axes.xmargin": 0.08,
    "axes.ymargin": 0.12,
    "legend.borderaxespad": 0.6,
    "legend.borderpad": 0.5,
    "legend.handlelength": 2.0,
    "legend.handletextpad": 0.9,
    "legend.columnspacing": 2.4,
    "legend.labelspacing": 0.6,
    "text.color": TEXT,
    "axes.labelcolor": AXIS,
    "xtick.color": AXIS,
    "ytick.color": AXIS,
    "lines.linewidth": LINE_W,
    "lines.markersize": MARKER_SIZE,
    "figure.figsize": SINGLE,
    "figure.dpi": DPI,
    "savefig.dpi": DPI,
    "figure.facecolor": FIG_BG,
    "axes.facecolor": FIG_BG,
    "savefig.facecolor": FIG_BG,
})


def panelScale(nPanels: int) -> float:
    """Deprecated: type is now a fixed absolute scale on every canvas."""
    return 1.0


def newFigure(nPanels: int = 1):
    """Return (fig, axes) with the shared size; axes is always a list."""
    size = DOUBLE if nPanels > 1 else SINGLE
    fig, axes = plt.subplots(1, nPanels, figsize=size)
    fig.patch.set_facecolor(FIG_BG)
    for ax in (axes if nPanels > 1 else [axes]):
        ax.set_facecolor(FIG_BG)
    return fig, list(axes) if nPanels > 1 else [axes]


def maybeTitle(ax, title: str | None) -> None:
    """Set an axes title on screen; no-op in paper mode."""
    if title and not PAPER:
        ax.set_title(title)


def maybeSuptitle(fig, title: str, **kwargs) -> None:
    """Set a figure suptitle on screen; no-op in paper mode."""
    if not PAPER:
        fig.suptitle(title, **kwargs)


def style(ax, title: str | None = None, xlabel: str | None = None,
          ylabel: str | None = None, gridAxis: str = "y") -> None:
    """Apply the shared axes conventions (title ignored in paper mode)."""
    # Horizontal hairline grid only, or none where direct labels carry it.
    if gridAxis:
        ax.grid(True, axis=gridAxis, alpha=GRID_ALPHA, color=GRID, linewidth=HAIRLINE)
        ax.grid(False, axis="x" if gridAxis == "y" else "y")
    else:
        ax.grid(False)
    for spine in HIDDEN_SPINES:
        ax.spines[spine].set_visible(False)
    for spine in ("bottom", "left"):
        ax.spines[spine].set_linewidth(STROKE)
        ax.spines[spine].set_color(AXIS)
    ax.tick_params(direction="out", length=TICK_LEN, width=STROKE, color=AXIS)
    maybeTitle(ax, title)
    if xlabel:
        ax.set_xlabel(caps(xlabel))
    if ylabel:
        ax.set_ylabel(caps(ylabel))
    fig = ax.figure
    fig._axisLabels = getattr(fig, "_axisLabels", []) + [
        (caps(xlabel) if xlabel else None, caps(ylabel) if ylabel else None)]


def _textArtists(fig):
    """Every visible text artist that carries figure type."""
    seen, out = set(), []

    def add(t):
        if t is None or id(t) in seen:
            return
        seen.add(id(t))
        if t.get_text().strip():
            out.append(t)

    for t in fig.texts:
        add(t)
    for ax in fig.axes:
        add(ax.title)
        add(ax.xaxis.label)
        add(ax.yaxis.label)
        for t in ax.texts:
            add(t)
        for t in ax.get_xticklabels():
            if ax.get_xlim()[0] <= t.get_position()[0] <= ax.get_xlim()[1]:
                add(t)
        for t in ax.get_yticklabels():
            if ax.get_ylim()[0] <= t.get_position()[1] <= ax.get_ylim()[1]:
                add(t)
        leg = ax.get_legend()
        if leg is not None:
            add(leg.get_title())
            for t in leg.get_texts():
                add(t)
    for leg in fig.legends:
        add(leg.get_title())
        for t in leg.get_texts():
            add(t)
    return out


def _refreshLegendPad(fig) -> None:
    if not fig.legends:
        return
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    top = max(leg.get_window_extent(renderer).y1 for leg in fig.legends)
    fig._legendPad = top / fig.bbox.height + LEGEND_GAP


def save(fig, path, rect=None) -> None:
    """Apply the fixed layout fractions and save at the exact canvas size."""
    if PAPER:
        bottom = getattr(fig, "_legendPad", 0.0) + BOTTOM_GAP
        fig.subplots_adjust(left=getattr(fig, "_left", LEFT_MARGIN),
                            right=RIGHT_MARGIN, top=TOP_MARGIN,
                            bottom=bottom, wspace=getattr(fig, "_wspace", WSPACE))
        # Keep the x label on canvas: lift the axes by whatever it overhangs.
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        # Keep the x label clear of the legend band.
        if fig.legends:
            legendTop = max(leg.get_window_extent(renderer).y1 for leg in fig.legends)
            xlabels = [ax.xaxis.label.get_window_extent(renderer)
                       for ax in fig.axes if ax.xaxis.label.get_text().strip()]
            if xlabels:
                lowest = min(b.y0 for b in xlabels)
                if lowest < legendTop + 6:
                    bottom += (legendTop + 6 - lowest) / fig.bbox.height
                    fig.subplots_adjust(bottom=bottom)
                    fig.canvas.draw()
        # Keep the x label on canvas: lift the axes by whatever it overhangs.
        floor = 0.02 * fig.bbox.height
        low = [ax.xaxis.label for ax in fig.axes]
        low += [t for ax in fig.axes for t in ax.get_xticklabels()]
        overhang = min([t.get_window_extent(renderer).y0 for t in low
                        if t.get_text().strip()] + [floor])
        if overhang < floor:
            bottom += (floor - overhang) / fig.bbox.height
            fig.subplots_adjust(bottom=bottom)
    else:
        fig.tight_layout(rect=rect or (0, 0, 1, 1))
    hook = getattr(fig, "_afterLayout", None)
    if hook is not None:
        hook()
    violations = auditLayout(fig) + auditFonts(fig)
    if violations:
        raise RuntimeError("layout audit failed for " + os.fspath(path) + ":\n"
                           + "\n".join(violations))
    path = os.fspath(path)
    meta = {"LayoutAudit": "pass", "FontAudit": "pass"}
    title = getattr(fig, "_figureTitle", None)
    if title:
        meta["FigureTitle"] = title
    labels = getattr(fig, "_axisLabels", [])
    for key, i in (("XAxisLabel", 0), ("YAxisLabel", 1)):
        vals = list(dict.fromkeys(l[i] for l in labels if l[i]))
        if vals:
            meta[key] = " | ".join(vals)
    fig.savefig(path, dpi=DPI, bbox_inches=None, facecolor=fig.get_facecolor(),
                metadata=meta)


def legendBelow(fig, ax, ncol: int = 2, pad: float = 0.16,
                fontScale: float = 0.7, title: str | None = None,
                handles=None, labels=None):
    """Legend below the axes: one row for <=4 entries, else two columns."""
    if handles is None:
        handles, labels = ax.get_legend_handles_labels()
    n = len(labels)
    cols = n if n <= 4 else 2
    legend = fig.legend(handles, labels, loc="lower center",
                        bbox_to_anchor=(0.5, 0.01),
                        bbox_transform=fig.transFigure, ncol=cols,
                        fontsize=LEGEND_SIZE, frameon=False,
                        columnspacing=1.2, handletextpad=0.4,
                        labelspacing=0.35, borderpad=0.2, handlelength=1.3,
                        title=title)
    if title:
        legend.get_title().set_fontsize(LEGEND_SIZE)
    fig.canvas.draw()
    top = legend.get_window_extent(fig.canvas.get_renderer()).y1 / fig.bbox.height
    fig._legendPad = top + LEGEND_GAP
    return legend


def _contained(outer, inner) -> bool:
    return (inner.x0 >= outer.x0 - 0.5 and inner.y0 >= outer.y0 - 0.5
            and inner.x1 <= outer.x1 + 0.5 and inner.y1 <= outer.y1 + 0.5)


def auditLayout(fig) -> list:
    """Return layout violations: text/legends inside the figure, legends off
    the axes, text clear of axes edges, spines, line paths and other text."""
    import math
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    figBox = fig.bbox
    axes = [ax for ax in fig.axes if ax.get_visible()]
    bad = []
    legends = list(fig.legends) + [ax.get_legend() for ax in axes
                                  if ax.get_legend() is not None]
    for legend in legends:
        box = legend.get_window_extent(renderer)
        if not _contained(figBox, box):
            bad.append(f"legend outside figure: {box.extents}")
        for ax in axes:
            if box.overlaps(ax.get_window_extent(renderer)):
                bad.append(f"legend intersects axes: {box.extents}")
            for label in (ax.xaxis.label, ax.yaxis.label):
                if label.get_text().strip() and box.overlaps(
                        label.get_window_extent(renderer)):
                    bad.append(f"legend overlaps axis label: {label.get_text()!r}")
    texts = _textArtists(fig)
    boxes = [(t, t.get_window_extent(renderer)) for t in texts]
    for text, box in boxes:
        if not _contained(figBox, box):
            bad.append(f"text outside figure: {text.get_text()!r} {box.extents}")
        for ax in axes:
            axBox = ax.get_window_extent(renderer)
            if box.overlaps(axBox) and not _contained(axBox, box):
                bad.append(f"text straddles axes: {text.get_text()!r} {box.extents}")
    for i, (ta, ba) in enumerate(boxes):
        for tb, bb in boxes[i + 1:]:
            if ba.overlaps(bb):
                bad.append(f"text overlaps text: {ta.get_text()!r} / {tb.get_text()!r}")
    for ax in axes:
        spineBoxes = [sp.get_window_extent(renderer) for sp in ax.spines.values()
                      if sp.get_visible()]
        samples = []
        for line in ax.lines:
            if not line.get_visible():
                continue
            try:
                verts = line.get_transform().transform(line.get_xydata())
            except Exception:
                continue
            for i, (px, py) in enumerate(verts):
                if math.isfinite(px) and math.isfinite(py):
                    samples.append((px, py))
                    if i:
                        qx, qy = verts[i - 1]
                        if math.isfinite(qx) and math.isfinite(qy):
                            samples.append(((px + qx) / 2, (py + qy) / 2))
        for text, box in boxes:
            for spineBox in spineBoxes:
                if spineBox.width > 0 and spineBox.height > 0 \
                        and box.overlaps(spineBox):
                    bad.append(f"text intersects spine: {text.get_text()!r}")
                    break
            for px, py in samples:
                if box.x0 <= px <= box.x1 and box.y0 <= py <= box.y1:
                    bad.append(f"text covers line: {text.get_text()!r}")
                    break
    return bad


def auditFonts(fig) -> list:
    """Every text artist must be between 10 and 26 pt."""
    bad = []
    for text in _textArtists(fig):
        size = text.get_fontsize()
        if size < 10 - 1e-6 or size > 26 + 1e-6:
            bad.append(f"font {size:g} pt outside 10-26: {text.get_text()!r}")
    return bad


def variant(color: str, i: int, n: int) -> tuple:
    """A same-hue shade of ``color`` for run i of n (0 = base color)."""
    base = mcolors.to_rgb(color)
    t = 0.0 if n <= 1 else 0.55 * i / (n - 1)
    # Paper mode darkens toward night so variants keep their contrast.
    anchor = mcolors.to_rgb(NIGHT) if PAPER else (1.0, 1.0, 1.0)
    return tuple(c + (a - c) * t for c, a in zip(base, anchor))


def roll(xs: list, w: int) -> list:
    """Rolling mean over a window of w."""
    return [sum(xs[max(0, i - w + 1):i + 1]) / len(xs[max(0, i - w + 1):i + 1])
            for i in range(len(xs))]


def star(ax, x, y, color, size: float | None = None) -> None:
    ms = size * 1.6 if size is not None else STAR_SIZE
    ax.plot(x, y, marker="*", markersize=ms,
            color=color,
            markeredgecolor=TEXT, markeredgewidth=STROKE,
            linestyle="None", zorder=5)


def lossPanel(ax, epochs, losses, color, label: str | None = None,
              smooth: int = 0, evalEpochs=None, evalLosses=None,
              evalLabel: str | None = None, title: str | None = None,
              ylabel: str = "Loss", linestyle: str = "-",
              marker: str = "o", evalLinestyle: str = "--",
              evalMarker: str = "s", raw: bool = True) -> None:
    """Train (raw + optional rolling mean) and eval loss versus epochs."""
    if raw:
        ax.plot(epochs, losses, marker=marker, markersize=MARKER_SIZE * 0.6,
                linestyle="None", alpha=ENVELOPE_ALPHA, color=color)
    if smooth:
        ax.plot(epochs, roll(list(losses), smooth), linewidth=LINE_W,
                linestyle=linestyle, marker=marker, color=color, label=label)
    else:
        ax.plot(epochs, losses, linewidth=LINE_W, linestyle=linestyle,
                marker=marker, color=color, label=label)
    if evalEpochs:
        ax.plot(evalEpochs, evalLosses, marker=evalMarker,
                markersize=MARKER_SIZE * 1.15,
                linestyle=evalLinestyle, linewidth=LINE_W, color=color,
                label=evalLabel or "eval")
    style(ax, title=title, xlabel="Epochs", ylabel=ylabel)


def f1Panel(ax, steps, f1s, color, label: str | None = None,
            title: str | None = None, annotateBest: bool = False,
            linestyle: str = "-", marker: str = "o") -> None:
    """Eval macro-F1 versus optimizer steps, optional best star + note."""
    ax.plot(steps, f1s, marker=marker, markersize=MARKER_SIZE,
            linewidth=LINE_W, linestyle=linestyle, color=color, label=label)
    if annotateBest:
        best = max(zip(steps, f1s), key=lambda pair: pair[1])
        star(ax, best[0], best[1], color)
        annotBest(ax, best[0], best[1], f"best {best[1]:.4f}\nstep {best[0]}")
    style(ax, title=title, xlabel="Steps", ylabel="Macro-F1")
