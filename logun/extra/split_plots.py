import json
import logging
import os
import textwrap
import matplotlib
import matplotlib.pyplot as plt

matplotlib.use("Agg")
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
    "split_categories.png",
)
TOP_N = 10

# Long Portuguese CVM category names, matched on ASCII-safe fragments because
# the upstream JSON stores them with broken accent encoding.
SHORT_LABELS = [
    ("dados econ", "Financial data"),
    ("comunicado ao mercado", "Market notice"),
    ("recupera", "Judicial recovery"),
    ("estatuto social", "Bylaws"),
    ("aviso aos", "Shareholder notice"),
    ("acordo de acionistas", "Shareholder agreement"),
    ("cdigo de conduta", "Code of conduct"),
    ("divulga", "Disclosure policy"),
    ("sustentabilidade", "Sustainability report"),
    ("partes relacionadas", "Related-party tx"),
    ("remunera", "Share-based pay"),
    ("regimento interno", "Committee rules"),
    ("negocia", "Trading policy"),
    ("governana", "Governance letter"),
    ("fato relevante", "Material fact"),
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
    yPos = list(range(len(labels)))[::-1]
    for y, tot, sel, color in zip(yPos, totalShare, selShare, colors):
        ax.plot([tot, sel], [y, y], color="#bbbbbb", linewidth=2.0, zorder=1)
        ax.scatter(tot, y, color="#888888", s=70, zorder=2)
        ax.scatter(sel, y, color=color, s=70, zorder=3, edgecolor="white", linewidth=0.8)

    ax.set_yticks(yPos)
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlabel("share")
    ax.set_title("Full-pool vs selected share per category", loc="left")
    ax.grid(axis="x", color="#eeeeee", zorder=0)
    ax.scatter([], [], color="#888888", s=70, label="full pool")
    ax.scatter([], [], color="#3366cc", s=70, label="selected")
    ax.legend(loc="lower right", fontsize=9, frameon=False)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    split = loadSplit(SPLIT_PATH)
    labels, totalShare, selShare = topCategories(
        split["by_category_total"], split["by_category_selected"]
    )
    os.makedirs(os.path.dirname(CATEGORIES_PLOT), exist_ok=True)

    cmap = plt.get_cmap("tab20")
    colors = [cmap(i % 20) for i in range(len(labels))]
    if labels[-1] == "Other":
        colors[-1] = (0.7, 0.7, 0.7, 1.0)

    fig, ax = plt.subplots(figsize=(12, 8))
    panelDumbbell(ax, labels, totalShare, selShare, colors)

    fig.suptitle("DSIR: full pool vs selected by category", fontsize=16)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(CATEGORIES_PLOT, dpi=220)

    print(f"Saved {CATEGORIES_PLOT}")
