"""Clean layered Sankeys (plotly, marin-style) for the SFT + DAPT pipelines.

Reads DAPT numbers live from logun/dataset/data/output/*.json; SFT counts
are baked-in run records (translate/ data files are not on disk).
Writes logun/extra/flow-sft.png + logun/extra/flow-dapt.png.
"""
import json
import logging
import os

import plot_style as ps
import plotly.graph_objects as go

logger = logging.getLogger(__name__)

EXTRA_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(os.path.dirname(EXTRA_DIR), "dataset", "data", "output")
SFT_PNG = os.path.join(EXTRA_DIR, "flow-sft.png")
DAPT_PNG = os.path.join(EXTRA_DIR, "flow-dapt.png")

BLUE = ps.SANKEY_BLUE
GREEN = ps.SANKEY_GREEN
AMBER = ps.SANKEY_AMBER
GREY = ps.SANKEY_GREY
RED = ps.SANKEY_RED


INK = ps.INK              # main-stream blue (marin-style monochrome)
PAPER_LOSS = ps.PAPER     # loss / side-stream grey
KEEP = ps.KEEP           # deliverable green
DROP = ps.DROP           # rejected red


def sankey(nodes, xs, ys, sources, targets, values, colors, nodeColors,
           title, out):
    fig = go.Figure(go.Sankey(
        arrangement="freeform",
        node=dict(label=nodes, x=xs, y=ys, pad=22, thickness=20,
                  color=nodeColors,
                  line=dict(color=ps.TRANSPARENT, width=0)),
        link=dict(source=sources, target=targets, value=values, color=colors),
    ))
    fig.update_layout(title=dict(text=title, font=dict(size=ps.SANKEY_TITLE_SIZE, color=ps.INK_TEXT)),
                      font=dict(size=ps.SANKEY_FONT_SIZE, color=ps.INK_TEXT),
                      margin=dict(l=10, r=30, t=50, b=10),
                      width=ps.SANKEY_SIZE[0], height=ps.SANKEY_SIZE[1])
    fig.write_image(out, scale=2)
    print(f"Saved {out}")


def sftFigure():
    # Run-record counts (translate/ data files not on disk; values conserved).
    sft, fgs, twt, fgh = 55484, 38091, 10038, 522
    pool = sft + fgs + twt + fgh          # 104135
    translated = 64692
    dupes = pool - translated             # 39443 covered by canon match
    final, echoes = 63162, 1523
    unmatched = translated - final - echoes   # 7 rows, no score match
    kept, below = 56300, final - 56300    # quality>=0.5 estimate
    nodes = ["SFT 55,484", "Fingpt-sentiment 38,091", "twitter 10,038",
             "FinGPT-headline 522", f"clean pool {pool:,}",
             f"translated {translated:,}", f"dupes (canon match) {dupes:,}",
             f"scored {translated:,}",
             f"final {final:,}", f"echoes+unmatched {echoes + unmatched:,}",
             f"kept (q>=0.5) ~{kept:,}", f"below ~{below:,}"]
    xs = [0.0, 0.0, 0.0, 0.0, 0.20, 0.40, 0.60, 0.60, 0.76, 0.76, 1.0, 1.0]
    ys = [0.16, 0.52, 0.76, 0.90, 0.32, 0.32, 0.88, 0.32, 0.28, 0.62, 0.20, 0.52]
    sources = [0, 1, 2, 3, 4, 4, 5, 6, 6, 7, 7]
    targets = [4, 4, 4, 4, 5, 6, 7, 8, 9, 10, 11]
    values = [sft, fgs, twt, fgh, translated, dupes, translated,
              final, echoes + unmatched, kept, below]
    linkColors = [BLUE] * 5 + [GREY, BLUE, BLUE, GREY, GREEN, RED]
    nodeColors = [INK] * 8 + [PAPER_LOSS, KEEP, DROP]
    sankey(nodes, xs, ys, sources, targets, values, linkColors, nodeColors,
           "SFT pipeline (rows) — concat, dedup, translate, score, 0.5 cut",
           SFT_PNG)


def daptFigure():
    with open(os.path.join(OUT_DIR, "manifest.json"), encoding="utf-8") as handle:
        manifest = json.load(handle)
    with open(os.path.join(OUT_DIR, "split-250M.json"), encoding="utf-8") as handle:
        split = json.load(handle)
    docs = manifest.get("documents_loaded", 189788)
    chunks = manifest["chunks_generated"]
    retained = manifest["chunks_retained"]
    filtered = chunks - retained
    sel = split["chunks_selected"]
    notsel = retained - sel
    cats = split["by_category_selected"]
    ranked = sorted(cats, key=cats.get, reverse=True)
    top, rest = ranked[:5], ranked[5:]
    other = sum(cats[k] for k in rest)

    nodes = ([f"CVM docs {docs:,}", f"chunked {chunks:,}",
              f"filtered {filtered:,}", f"retained {retained:,}",
              f"not selected {notsel:,}", f"corpus-250M {sel:,}"]
             + [f"{k} {cats[k]:,}" for k in top] + [f"other {other:,}"])
    n = len(nodes)
    xs = [0.0, 0.22, 0.22, 0.44, 0.44, 0.66] + [1.0] * (n - 6)
    ys = [0.30, 0.34, 0.92, 0.34, 0.92, 0.30] + [0.08, 0.24, 0.40, 0.56, 0.72, 0.88]
    sources = [0, 1, 1, 3, 3, 5, 5, 5, 5, 5, 5]
    targets = [1, 2, 3, 4, 5] + list(range(6, n))
    values = ([chunks, filtered, retained, notsel, sel]
              + [cats[k] for k in top] + [other])
    linkColors = [BLUE, GREY, BLUE, GREY, BLUE] + [BLUE] * 5 + [AMBER]
    nodeColors = [INK, INK, PAPER_LOSS, INK, PAPER_LOSS, INK] + [INK] * 5 + [PAPER_LOSS]
    sankey(nodes, xs, ys, sources, targets, values, linkColors, nodeColors,
           "DAPT pipeline (chunks) — chunk, filter, DSIR-select, by category",
           DAPT_PNG)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    sftFigure()
    daptFigure()
