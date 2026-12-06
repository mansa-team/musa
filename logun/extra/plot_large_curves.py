"""Per-purpose figures for the logun-large runs.

Data (Hub heitorrosa/logun-large, read-only):
  DAPT large            dapt/checkpoint-4362/trainer_state.json
  Logun-large SFT+DAPT  sft/checkpoint-3204/trainer_state.json
  NorBERTo-large SFT    norberto/sft/checkpoint-3204/trainer_state.json

Outputs (this directory):
  dapt-large-loss.png     DAPT MLM loss, train + eval vs epochs
  logun-large-loss-f1.png SFT+DAPT: loss vs epochs, macro-F1 vs steps
  norberto-large-loss-f1.png no-DAPT: loss vs epochs, macro-F1 vs steps

Run: python logun/extra/plot_large_curves.py
"""
import json
import os
from pathlib import Path

import plot_style as ps
from huggingface_hub import hf_hub_download

REPO = "heitorrosa/logun-large"
OUT = Path(__file__).resolve().parent
ENV = OUT.parent / ".env"
# SFT train loss is logged summed over grad-accum micro-batches (same as plot_sft.py).
GA = 16
W = 20

FILES = {
    "dapt": "dapt/checkpoint-4362/trainer_state.json",
    "logun": "sft/checkpoint-3204/trainer_state.json",
    "norberto": "norberto/sft/checkpoint-3204/trainer_state.json",
}


def loadToken() -> None:
    if os.environ.get("HF_TOKEN") or not ENV.exists():
        return
    for line in ENV.read_text(encoding="utf-8").splitlines():
        if line.startswith("HF_TOKEN="):
            os.environ["HF_TOKEN"] = line.split("=", 1)[1].strip()
            return


def loadHistory(key: str) -> list:
    path = hf_hub_download(REPO, FILES[key])
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)["log_history"]


def split(hist: list, scale: float) -> dict:
    tr = sorted((e["epoch"], e["loss"] / scale, e["step"]) for e in hist
                if "loss" in e and "eval_loss" not in e and "epoch" in e)
    evl = sorted((e["epoch"], e["eval_loss"], e["step"]) for e in hist
                 if e.get("eval_loss") is not None and e.get("epoch") is not None)
    f1 = sorted((e["step"], e["eval_macro_f1"], e["epoch"]) for e in hist
                if e.get("eval_macro_f1") is not None)
    return {"tr": tr, "evl": evl, "f1": f1}


def drawLoss(ax, data: dict, title: str, color: str) -> None:
    tr, evl = data["tr"], data["evl"]
    ps.lossPanel(
        ax,
        [t[0] for t in tr],
        [t[1] for t in tr],
        color,
        label=f"train (mean{W})",
        smooth=W,
        evalEpochs=[t[0] for t in evl],
        evalLosses=[t[1] for t in evl],
        title=title,
    )
    best = min(evl, key=lambda t: t[1])
    ps.star(ax, best[0], best[1], ps.LINEAGE_COLORS["DAPT-large"])
    ax.annotate(f"min eval {best[1]:.4f}\nepoch {best[0]:.2f}", (best[0], best[1]),
                textcoords="offset points", xytext=(8, 12),
                fontsize=ps.ANNOT_SIZE)


def main() -> None:
    loadToken()
    hist = {key: loadHistory(key) for key in FILES}
    dapt = split(hist["dapt"], 1)
    logun = split(hist["logun"], GA)
    norberto = split(hist["norberto"], GA)

    # 1. DAPT MLM loss only
    fig, (ax,) = ps.newFigure()
    drawLoss(ax, dapt, "Logun-large DAPT (MLM)", ps.LINEAGE_COLORS["DAPT-large"])
    ps.save(fig, OUT / "dapt-large-loss.png")
    print("saved dapt-large-loss.png", flush=True)

    # 2. DAPT+SFT run: loss + macro-F1
    fig, (axl, axf) = ps.newFigure(2)
    drawLoss(axl, logun, "Logun-large SFT (DAPT + SFT): loss",
             ps.LINEAGE_COLORS["Logun-large"])
    ps.f1Panel(axf, [t[0] for t in logun["f1"]], [t[1] for t in logun["f1"]],
               ps.LINEAGE_COLORS["Logun-large"],
               title="Logun-large SFT (DAPT + SFT): macro-F1",
               annotateBest=True)
    ps.save(fig, OUT / "logun-large-loss-f1.png")
    print("saved logun-large-loss-f1.png", flush=True)

    # 3. no-DAPT run: loss + macro-F1
    fig, (axl, axf) = ps.newFigure(2)
    drawLoss(axl, norberto, "NorBERTo-large SFT (no DAPT): loss",
             ps.LINEAGE_COLORS["NorBERTo-large"])
    ps.f1Panel(axf, [t[0] for t in norberto["f1"]], [t[1] for t in norberto["f1"]],
               ps.LINEAGE_COLORS["NorBERTo-large"],
               title="NorBERTo-large SFT (no DAPT): macro-F1",
               annotateBest=True)
    ps.save(fig, OUT / "norberto-large-loss-f1.png")
    print("saved norberto-large-loss-f1.png", flush=True)


if __name__ == "__main__":
    main()
