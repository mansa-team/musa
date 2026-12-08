"""Rank every Financial PhraseBank result by macro-F1 (horizontal bars).

Data: logun/bench/financial_phrasebank/results/*.json (slug, model, acc, f1).
Output: bench-ranking.png (1600x1120).
Run: python logun/extra/plot_bench_ranking.py
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt

import plot_style as ps

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "bench" / "financial_phrasebank" / "results"


def family(model: str) -> tuple:
    """(family name, color) for a model id."""
    m = model.lower()
    if "heitorrosa/logun" in m:
        return "Logun", ps.MODEL_COLORS["Logun"]
    if "norberto" in m:
        return "NorBERTo", ps.MODEL_COLORS["NorBERTo"]
    if any(t in m for t in ("portuguese", "pt-br", "pt_br", "ptbr", "b3rta")):
        return "Other Portuguese encoder", ps.OKABE_ITO["green"]
    return "English / other", ps.NEUTRAL


def displayName(slug: str) -> str:
    """Compact, fully readable model name for the y axis."""
    name = (slug.replace("modernbert", "ModernBERT")
                .replace("norberto", "NorBERTo")
                .replace("logun", "Logun")
                .replace("finbert-ptbr", "FinBERT-PT")
                .replace("deb3rta", "DeB3RTa")
                .replace("-portuguese", "-pt")
                .replace("-large-pt", "-L")
                .replace("-base-pt", "-B"))
    return name


def main() -> None:
    rows = []
    for path in sorted(RESULTS.glob("*.json")):
        with open(path, encoding="utf-8") as handle:
            data = json.load(handle)
        name, color = family(data["model"])
        rows.append((data["slug"], data["f1"], data["acc"], name, color))
    rows.sort(key=lambda r: r[1], reverse=True)

    fig, (ax,) = ps.newFigure()
    fig._left = 0.20  # long benchmark names must be fully visible
    ys = range(len(rows))
    ps.barh(ax, list(ys), [r[1] for r in rows], color=[r[4] for r in rows])
    ax.set_yticks(list(ys))
    ax.set_yticklabels([displayName(r[0]) for r in rows])
    ax.invert_yaxis()
    ax.set_xlim(0, max(r[1] for r in rows) * 1.45)
    for y, (_, f1, acc, _, _) in zip(ys, rows):
        # Outside the bar end with a 4 pt offset, so it never sits on an edge.
        ps.annot(ax, f"{f1:.4f} F1 / {acc:.4f} acc", (f1, y), xytext=(4, 0),
                 ha="left", va="center", color=ps.TEXT)

    seen = {}
    for _, _, _, name, color in rows:
        seen.setdefault(name, color)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in seen.values()]
    ps.legendBelow(fig, ax, ncol=2, pad=0.20, title=ps.caps("Family"),
                   handles=handles, labels=list(seen))
    ps.style(ax, xlabel="Macro-F1", gridAxis="x")
    ps.figureTitle(ax, "FINANCIAL PHRASEBANK \u00b7 F1", center=False)

    def verifyLabels():
        fig.canvas.draw()
        r = fig.canvas.get_renderer()
        axBox = ax.get_window_extent(r)
        for t in ax.get_yticklabels():
            b = t.get_window_extent(r)
            if b.x0 < 0 or b.x1 > axBox.x0:
                raise RuntimeError(f"bench label cut off: {t.get_text()!r} "
                                   f"x0={b.x0:.1f} x1={b.x1:.1f} axes={axBox.x0:.1f}")

    fig._afterLayout = verifyLabels
    ps.save(fig, HERE / "bench-ranking.png")
    print("saved bench-ranking.png", flush=True)


if __name__ == "__main__":
    main()
