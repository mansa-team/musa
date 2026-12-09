import json
import logging
import os
import textwrap
import plot_style as ps
logger = logging.getLogger(__name__)

SPLIT_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "dataset",
    "data",
    "output",
    "split-250M.json",
)
CATEGORIES_PLOT = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "split-categories.png",
)
TOP_N = 10

# Hue-separated categorical colors for the selected dots (dark enough to read
# on the paper background); "Other" stays neutral.
CATEGORY_COLORS = [
    "#183D31", "#4E6E7A", "#A8673F", "#7C9522", "#7A4E8C",
    "#2E7D8F", "#8C6D31", "#B05A78", "#4F7F3A", "#8C5A2B",
    "#6B6B6B",
]

# Long Portuguese CVM category names, matched on ASCII-safe fragments because
# the upstream JSON stores them with broken accent encoding.
SHORT_LABELS = [
    ("dados econ", "Financial"),
    ("comunicado ao mercado", "Mkt notice"),
    ("recupera", "Judicial"),
    ("estatuto social", "Bylaws"),
    ("aviso aos", "Sh. notice"),
    ("acordo de acionistas", "Sh. agreement"),
    ("cdigo de conduta", "Code conduct"),
    ("divulga", "Disclosure"),
    ("sustentabilidade", "Sustain."),
    ("partes relacionadas", "Related"),
    ("remunera", "Share-based"),
    ("regimento interno", "Committee"),
    ("negocia", "Trading"),
    ("governana", "Governance"),
    ("fato relevante", "Material"),
]


def loadSplit(path: str) -> dict:
    if not os.path.exists(path):
        from huggingface_hub import hf_hub_download

        logger.info("Local split JSON missing, downloading output/split-250M.json")
        path = hf_hub_download(
            repo_id="heitorrosa/cvm-corpus",
            filename="output/split-250M.json",
            repo_type="dataset",
        )
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def shortLabel(raw: str) -> str:
    asciiKey = "".join(ch for ch in raw.lower() if ch.isascii())
    asciiKey = " ".join(asciiKey.split())
    for needle, label in SHORT_LABELS:
        if needle in asciiKey:
            return label
    return textwrap.shorten(raw.strip(), width=22, placeholder="\u2026")


def topCategories(totals: dict, selected: dict) -> tuple:
    ranked = sorted(totals, key=lambda key: totals[key], reverse=True)
    top = ranked[:TOP_N]
    rest = ranked[TOP_N:]

    totalSum = sum(totals.values())
    selSum = sum(selected.values())

    labels = [shortLabel(key) for key in top] + ["Other"]
    totalShare = [totals[key] / totalSum for key in top]
    selShare = [selected.get(key, 0) / selSum for key in top]

    totalShare.append(sum(totals[key] for key in rest) / totalSum)
    selShare.append(sum(selected.get(key, 0) for key in rest) / selSum)

    return labels, totalShare, selShare


def panelDumbbell(ax, labels, totalShare, selShare, colors) -> None:
    from matplotlib.lines import Line2D
    yPos = list(range(len(labels)))[::-1]
    for i, (y, tot, sel, color) in enumerate(zip(yPos, totalShare, selShare, colors)):
        ax.plot([tot, sel], [y, y], color=ps.LIGHT, linewidth=ps.LINE_W, zorder=1)
        ax.scatter(tot, y, color=ps.NEUTRAL, s=ps.MARKER_MEDIUM, marker=ps.marker(i), zorder=2)
        ax.scatter(sel, y, color=color, s=ps.MARKER_LARGE, marker=ps.marker(i),
                   zorder=3, edgecolor=ps.FOREST, linewidth=ps.THIN_W)
        ps.annot(ax, f"{sel:.2f}", (max(tot, sel), y), xytext=(4, 0),
                 ha="left", va="center", color=ps.TEXT, boxed=False)

    ax.set_yticks(yPos)
    ax.set_yticklabels(labels)
    ps.style(ax, title="Full-pool vs selected share per category", xlabel="Share",
             gridAxis=None)

    # Legend mirrors the actual per-row markers and colors.
    handles = [Line2D([], [], marker="o", color=ps.NEUTRAL, linestyle="",
                      markersize=ps.msize(1.15), label="full pool")]
    for i, (label, color) in enumerate(zip(labels, colors)):
        handles.append(Line2D([], [], marker=ps.marker(i), color=color,
                              linestyle="", markersize=ps.msize(1.4), label=label))
    ps.legendBelow(ax.figure, ax, ncol=3, pad=0.24,
                   handles=handles, labels=[h.get_label() for h in handles])


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    split = loadSplit(SPLIT_PATH)
    labels, totalShare, selShare = topCategories(
        split["by_category_total"], split["by_category_selected"]
    )
    os.makedirs(os.path.dirname(CATEGORIES_PLOT), exist_ok=True)

    colors = [CATEGORY_COLORS[i % len(CATEGORY_COLORS)] for i in range(len(labels))]
    if labels[-1] == "Other":
        colors[-1] = ps.LIGHT

    fig, (ax,) = ps.newFigure()
    fig._left = 0.16
    panelDumbbell(ax, labels, totalShare, selShare, colors)
    ax.set_xlim(0, 1.15)

    ps.figureTitle(fig, "SFT DATA SHARE BY CATEGORY", center=True)
    ps.save(fig, CATEGORIES_PLOT, rect=(0, 0, 1, 0.98))

    print(f"Saved {CATEGORIES_PLOT}")
