"""Paper-mode style check for logun/extra figures.

Verifies (1) WCAG contrast of every series/text color against the paper
background, (2) every expected PNG exists at its exact pixel size and is
non-blank, with no PDF anywhere, (3) no unguarded set_title/suptitle in
paper figures, and (4) PLOT_INDEX.md lists every PNG with its pixel size.

Run: python logun/extra/check_style.py
"""
import math
import re
import sys
from pathlib import Path

from PIL import Image, ImageStat

import plot_style as ps
from matplotlib import font_manager

HERE = Path(__file__).resolve().parent
BG = ps.FIG_BG

# (png stem, figure class) -> exact pixel canvas per class
PIXELS = {"single": (1600, 1120), "double": (2240, 1120)}
EXPECTED = [
    ("logun-base-f1-vs-steps", "single"),
    ("logun-base-loss-vs-epochs", "single"),
    ("logun-base-scaling-f1", "single"),
    ("norberto-base-f1-vs-steps", "single"),
    ("norberto-base-loss-vs-epochs", "single"),
    ("norberto-base-scaling-f1", "single"),
    ("logun-base-hero-f1-vs-steps", "single"),
    ("logun-base-hero-loss-vs-epochs", "single"),
    ("norberto-base-hero-f1-vs-steps", "single"),
    ("norberto-base-hero-loss-vs-epochs", "single"),
    ("dapt-base-loss", "single"),
    ("dapt-large-loss", "single"),
    ("logun-large-loss-f1", "double"),
    ("norberto-large-loss-f1", "double"),
    ("logun-base-loss-f1", "double"),
    ("norberto-base-loss-f1", "double"),
    ("logun-base-hero-loss-f1", "double"),
    ("norberto-base-hero-loss-f1", "double"),
    ("mlm-holdout-base", "double"),
    ("mlm-holdout-large", "double"),
    ("bench-ranking", "single"),
    ("split-categories", "single"),
    ("autoresearch-progress", "single"),
]


def luminance(color: str) -> float:
    r, g, b = (int(color.lstrip("#")[i:i + 2], 16) / 255 for i in (0, 2, 4))

    def channel(c: float) -> float:
        return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4

    return 0.2126 * channel(r) + 0.7152 * channel(g) + 0.0722 * channel(b)


def contrast(a: str, b: str) -> float:
    la, lb = luminance(a), luminance(b)
    hi, lo = max(la, lb), min(la, lb)
    return (hi + 0.05) / (lo + 0.05)


def checkContrast() -> bool:
    series = {}
    series.update({f"gate {k}": v for k, v in ps.GATE_COLORS.items()})
    series.update({f"model {k}": v for k, v in ps.MODEL_COLORS.items()})
    series.update({f"lineage {k}": v for k, v in ps.LINEAGE_COLORS.items()})
    series.update({"keep": ps.KEEP, "drop": ps.DROP, "dapt": ps.DAPT,
                   "neutral": ps.NEUTRAL, "light": ps.LIGHT})
    text = {"text": ps.TEXT, "secondary": ps.SECONDARY, "axis": ps.AXIS}

    ok = True
    for name, color in series.items():
        ratio = contrast(color, BG)
        if ratio < 3.0:
            ok = False
            print(f"FAIL series {name} {color}: {ratio:.2f} < 3.0")
    for name, color in text.items():
        ratio = contrast(color, BG)
        if ratio < 4.5:
            ok = False
            print(f"FAIL text {name} {color}: {ratio:.2f} < 4.5")
    print("CONTRAST_OK" if ok else "CONTRAST_FAIL")
    return ok


def _lab(color: str) -> tuple:
    """sRGB hex -> CIE L*a*b* (D65)."""
    r, g, b = (int(color.lstrip("#")[i:i + 2], 16) / 255 for i in (0, 2, 4))

    def lin(c: float) -> float:
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4

    r, g, b = lin(r), lin(g), lin(b)
    x = (r * 0.4124 + g * 0.3576 + b * 0.1805) / 0.95047
    y = r * 0.2126 + g * 0.7152 + b * 0.0722
    z = (r * 0.0193 + g * 0.1192 + b * 0.9505) / 1.08883

    def f(t: float) -> float:
        return t ** (1 / 3) if t > 0.008856 else 7.787 * t + 16 / 116

    fx, fy, fz = f(x), f(y), f(z)
    return (116 * fy - 16, 500 * (fx - fy), 200 * (fy - fz))


def deltaE76(a: str, b: str) -> float:
    return math.dist(_lab(a), _lab(b))


def checkGates() -> bool:
    """Every pair of gate colors must be distinguishable (CIE76 dE >= 20)."""
    keys = list(ps.GATE_COLORS)
    ok = True
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            d = deltaE76(ps.GATE_COLORS[a], ps.GATE_COLORS[b])
            if d < 20:
                ok = False
                print(f"FAIL gates {a} vs {b}: dE76 {d:.1f} < 20")
    print("GATES_OK" if ok else "GATES_FAIL")
    return ok


def checkFonts() -> bool:
    """Report where each configured family resolves; fail if a bundled face is
    present but matplotlib fell back to DejaVu."""
    bundled = any(ps.FONT_DIR and Path(ps.FONT_DIR).glob("*.ttf"))
    ok = True
    for role, name in (("text", ps.FONT), ("annotation", ps.ANNOT_FONT)):
        path = font_manager.findfont(name)
        print(f"FONT {role}: {name} -> {path}")
        if bundled and "DejaVu" in Path(path).name:
            ok = False
            print(f"FAIL {role} font {name} fell back to {path}")
    print("FONTS_OK" if ok else "FONTS_FAIL")
    return ok


def checkIdentity() -> bool:
    ok = True
    if ps.FIG_BG != "#F4F5F0":
        ok = False
        print(f"FAIL figure background {ps.FIG_BG} != #F4F5F0")
    for key in ("figure.facecolor", "axes.facecolor", "savefig.facecolor"):
        if ps.plt.rcParams[key] != ps.FIG_BG:
            ok = False
            print(f"FAIL rcParams {key}={ps.plt.rcParams[key]}")
    markers = [ps.marker(i) for i in range(len(ps.MARKER_CYCLE))]
    if len(set(markers)) != len(markers):
        ok = False
        print(f"FAIL marker cycle not unique: {markers}")
    gateMarkers = [v[1] for v in ps.GATE_STYLES.values()]
    if len(set(gateMarkers)) != len(gateMarkers):
        ok = False
        print(f"FAIL gate markers not unique: {gateMarkers}")
    if not set(gateMarkers) <= set(ps.MARKER_CYCLE):
        ok = False
        print(f"FAIL gate markers outside the cycle: {gateMarkers}")
    print("IDENTITY_OK" if ok else "IDENTITY_FAIL")
    return ok


def checkTypeScale() -> bool:
    """The absolute type scale stays inside the 10-26 pt print range."""
    sizes = {"shared title": ps.SHARED_TITLE_SIZE, "panel title": ps.TITLE_SIZE,
             "axis label": ps.LABEL_SIZE, "tick": ps.TICK_SIZE,
             "legend": ps.LEGEND_SIZE, "annotation": ps.ANNOT_SIZE}
    ok = True
    for name, size in sizes.items():
        if not 10 <= size <= 26:
            ok = False
            print(f"FAIL type size {name}: {size} outside 10-26")
    print("TYPE_SCALE_OK" if ok else "TYPE_SCALE_FAIL")
    return ok


def checkFiles() -> bool:
    ok = True
    for stem, cls in EXPECTED:
        png = HERE / (stem + ".png")
        if not png.exists():
            ok = False
            print(f"FAIL missing {png.name}")
            continue
        img = Image.open(png)
        if img.size != PIXELS[cls]:
            ok = False
            print(f"FAIL size {png.name}: {img.size} != {PIXELS[cls]}")
        std = ImageStat.Stat(img.convert("L")).stddev[0]
        if std <= 5:
            ok = False
            print(f"FAIL blank {png.name} std={std:.2f}")
    pdfs = sorted(p.name for p in HERE.glob("*.pdf"))
    if pdfs:
        ok = False
        print(f"FAIL PDFs must not exist: {pdfs}")
    print("FILES_OK" if ok else "FILES_FAIL")
    return ok


def checkLayout() -> bool:
    """Every regenerated PNG carries a passing layout audit (text/legend boxes
    inside the figure, no legend over the data area)."""
    ok = True
    for stem, _ in EXPECTED:
        png = HERE / (stem + ".png")
        if not png.exists():
            continue
        with Image.open(png) as img:
            verdict = img.info.get("LayoutAudit")
            fonts = img.info.get("FontAudit")
        if verdict != "pass":
            ok = False
            print(f"FAIL layout audit {png.name}: {verdict or 'missing'}")
        if fonts != "pass":
            ok = False
            print(f"FAIL font audit {png.name}: {fonts or 'missing'}")
    print("LAYOUT_OK" if ok else "LAYOUT_FAIL")
    return ok


def checkTitles() -> bool:
    ok = True
    for path in HERE.glob("*.py"):
        if path.name in ("plot_style.py", "check_style.py"):
            continue
        for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if re.search(r"\.(set_title|suptitle)\(", line):
                ok = False
                print(f"FAIL unguarded title {path.name}:{n}: {line.strip()}")
    print("TITLES_OK" if ok else "TITLES_FAIL")
    return ok


def checkTitleNames() -> bool:
    """Every PNG carries a MODEL \u00b7 METRIC title with an approved model."""
    ok = True
    for stem, _ in EXPECTED:
        png = HERE / (stem + ".png")
        if not png.exists():
            continue
        with Image.open(png) as img:
            title = img.info.get("FigureTitle")
        if not title or not ps.TITLE_RE.match(title) \
                or ps.titlePrefix(title) is None:
            ok = False
            print(f"FAIL figure title {png.name}: {title!r}")
    print("TITLE_NAMES_OK" if ok else "TITLE_NAMES_FAIL")
    return ok


def checkAxisLabels() -> bool:
    """Every axis label on the 19 figures comes from the approved set."""
    ok = True
    for stem, _ in EXPECTED:
        png = HERE / (stem + ".png")
        if not png.exists():
            continue
        with Image.open(png) as img:
            raw = [img.info.get("XAxisLabel"), img.info.get("YAxisLabel")]
        labels = [l for s in raw if s for l in s.split(" | ")]
        if not labels:
            ok = False
            print(f"FAIL axis labels {png.name}: none recorded")
        for label in labels:
            if label not in ps.APPROVED_AXIS_LABELS:
                ok = False
                print(f"FAIL axis label {png.name}: {label!r}")
    print("AXIS_LABELS_OK" if ok else "AXIS_LABELS_FAIL")
    return ok


def checkSources() -> bool:
    """No numeric font or marker sizes outside plot_style.py."""
    ok = True
    for path in HERE.glob("*.py"):
        if path.name in ("plot_style.py", "check_style.py"):
            continue
        for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            hit = (re.search(r"fontsize\s*=\s*[0-9]", line)
                   or re.search(r"markersize\s*=\s*[0-9]", line)
                   or re.search(r"\bms\s*=\s*[0-9]", line))
            if ".scatter(" in line and re.search(r"\bs\s*=\s*[0-9]", line):
                hit = True
            if "star(" in line and re.search(r"\bsize\s*=\s*[0-9]", line):
                hit = True
            if hit:
                ok = False
                print(f"FAIL numeric size literal {path.name}:{n}: {line.strip()}")
    print("SOURCES_OK" if ok else "SOURCES_FAIL")
    return ok


def checkIndex() -> bool:
    index = HERE / "PLOT_INDEX.md"
    if not index.exists():
        print("FAIL missing PLOT_INDEX.md")
        return False
    text = index.read_text(encoding="utf-8")
    ok = True
    if ".pdf" in text.lower():
        ok = False
        print("FAIL PLOT_INDEX.md still mentions PDF")
    for stem, cls in EXPECTED:
        w, h = PIXELS[cls]
        for token in (stem + ".png", f"{w}x{h}"):
            if token not in text:
                ok = False
                print(f"FAIL PLOT_INDEX.md missing {token}")
    print("INDEX_OK" if ok else "INDEX_FAIL")
    return ok


if __name__ == "__main__":
    results = [checkContrast(), checkGates(), checkFonts(), checkTypeScale(),
               checkIdentity(),
               checkFiles(), checkLayout(), checkTitles(), checkTitleNames(),
               checkAxisLabels(), checkSources(), checkIndex()]
    sys.exit(0 if all(results) else 1)
