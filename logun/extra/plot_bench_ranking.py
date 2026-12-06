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


def main() -> None:
    rows = []
    for path in sorted(RESULTS.glob("*.json")):
        with open(path, encoding="utf-8") as handle:
            data = json.load(handle)
        name, color = family(data["model"])
        rows.append((data["slug"], data["f1"], data["acc"], name, color))
    rows.sort(key=lambda r: r[1], reverse=True)

    fig, (ax,) = ps.newFigure()
    ys = range(len(rows))
    ax.barh(list(ys), [r[1] for r in rows], color=[r[4] for r in rows],
            edgecolor=ps.AXIS, linewidth=0.5)
    ax.set_yticks(list(ys))
    ax.set_yticklabels([r[0] for r in rows])
    ax.invert_yaxis()
    ax.set_xlim(0, 1.18)
    for y, (_, f1, acc, _, _) in zip(ys, rows):
        ax.text(f1 + 0.005, y, f"{f1:.4f} F1 / {acc:.4f} acc",
                va="center", fontsize=ps.ANNOT_SIZE, color=ps.TEXT)

    seen = {}
    for _, _, _, name, color in rows:
        seen.setdefault(name, color)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in seen.values()]
    ax.legend(handles, list(seen), loc="lower right", title="Family")
    ps.style(ax, title="Financial PhraseBank: macro-F1 by model",
             xlabel="Macro F1 (bar label: F1 / accuracy)")
    ps.save(fig, HERE / "bench-ranking.png")
    print("saved bench-ranking.png", flush=True)


if __name__ == "__main__":
    main()
