"""Regenerate the three SFT paper figures from Hub trainer_state.json data.

Data source: Hub repo heitorrosa/logun-base, run folders sft-0.5/ ... sft-0.8/
(read-only Hub access; latest checkpoint's trainer_state.json per run gives
train history + eval history).

Outputs (into this script's directory, i.e. logun/extra/):
  (1) f1-vs-steps.png - eval macro-F1 vs optimizer steps, LINEAR x
  (2) loss-vs-epochs.png - two panels: train and eval loss, one line per gate
  (3) scaling-f1.png - best eval-F1 vs train rows, log-scale x

Matplotlib (+numpy) only. Run from anywhere: python logun/extra/plot_sft.py
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import plot_style as ps
from huggingface_hub import hf_hub_download, list_repo_files

REPO = "heitorrosa/logun-base"
RUNS = ["sft-0.5", "sft-0.6", "sft-0.7", "sft-0.8"]
LABELS = {"sft-0.5": "q>=0.5", "sft-0.6": "q>=0.6", "sft-0.7": "q>=0.7", "sft-0.8": "q>=0.8"}
# Hardcoded train-row counts per threshold (fixed dataset snapshot).
NROWS = {"sft-0.5": 56999, "sft-0.6": 46853, "sft-0.7": 34476, "sft-0.8": 18682}
GA = 16  # train loss is logged over grad-accum micro-batches; adjust it back
OUT = Path(__file__).resolve().parent
OUT.mkdir(parents=True, exist_ok=True)

# Lineage switch: logun = DAPT base + sft-*; norberto = no-DAPT base + norberto/sft-*
LINEAGES = {
    "logun": {"prefix": "", "title": "Logun-base SFT (DAPT)", "outPrefix": "logun-base-"},
    "norberto": {"prefix": "norberto/", "title": "NorBERTo-base SFT (no DAPT)", "outPrefix": "norberto-base-"},
}


def main():
    lineage = sys.argv[1] if len(sys.argv) > 1 else "logun"
    if lineage not in LINEAGES:
        raise SystemExit(f"unknown lineage {lineage!r}; expected 'logun' or 'norberto'")
    cfg = LINEAGES[lineage]
    prefix, title, outPrefix = cfg["prefix"], cfg["title"], cfg["outPrefix"]
    MODEL = "NORBERTO-BASE" if lineage == "norberto" else "LOGUN-BASE"
    COLORS = {run: ps.GATE_COLORS[LABELS[run]] for run in RUNS}

    allf = list_repo_files(REPO)
    data = {}
    for run in RUNS:  # latest checkpoint per run
        nums = sorted({int(p.split("checkpoint-")[1].split("/")[0])
                       for p in allf
                       if p.startswith(prefix + run + "/checkpoint-") and "/trainer_state.json" in p})
        for ck in sorted(nums, reverse=True):
            try:
                p = hf_hub_download(REPO, f"{prefix}{run}/checkpoint-{ck}/trainer_state.json")
                data[run] = json.load(open(p)).get("log_history", [])
                print(f"{run}: ckpt-{ck} n_log={len(data[run])}", flush=True)
                break
            except Exception as e:
                print(f"skip {run}/{ck}: {type(e).__name__}")

    parsed = {}
    for run, hist in data.items():
        tr = sorted([(e["step"], e["loss"] / GA, e.get("epoch")) for e in hist
                     if "loss" in e and "eval_loss" not in e])
        evf = sorted([(e["step"], e.get("eval_macro_f1")) for e in hist
                      if e.get("eval_macro_f1") is not None])
        evl = sorted([(e.get("epoch"), e.get("eval_loss"), e.get("step")) for e in hist
                      if e.get("eval_loss") is not None and e.get("epoch") is not None])
        f1e = sorted([(e.get("epoch"), e.get("eval_macro_f1"), e.get("step")) for e in hist
                      if e.get("eval_macro_f1") is not None])
        best = max(evf, key=lambda t: t[1])
        be = next((t for t in f1e if t[2] == best[0]), None)
        parsed[run] = (tr, evf, evl, best, be)
        print(f"BEST {run}: step={best[0]} macroF1={best[1]:.4f} "
              f"epoch={be[0] if be else None} n_train={len(tr)} n_eval={len(evf)}", flush=True)

    # (1) eval macro-F1 vs optimizer steps, LINEAR x
    fig, (ax,) = ps.newFigure()
    for run in RUNS:
        _, evf, _, best, _ = parsed[run]
        xs, ys = zip(*evf)
        ps.f1Panel(ax, xs, ys, COLORS[run],
                   label=f"{LABELS[run]} (best {best[1]:.4f})", title=title,
                   linestyle=ps.GATE_STYLES[LABELS[run]][0],
                   marker=ps.GATE_STYLES[LABELS[run]][1])
        ps.star(ax, best[0], best[1], COLORS[run])
    champ = max(RUNS, key=lambda r: parsed[r][3][1])
    cb = parsed[champ][3]
    ps.annotBest(ax, cb[0], cb[1], f"best {cb[1]:.4f}\n{LABELS[champ]}",
                 color=ps.TEXT, mode="best")
    ps.figureTitle(ax, f"{MODEL} \u00b7 SFT F1 VS STEPS", center=False)
    ps.legendBelow(fig, ax, ncol=2, pad=0.19)
    ps.save(fig, OUT / (outPrefix + "f1-vs-steps.png"))
    print(f"saved {outPrefix}f1-vs-steps.png", flush=True)

    # (2) threshold comparison: one axes, smoothed solid train + dashed eval
    fig, (ax,) = ps.newFigure()
    for run in RUNS:
        tr, _, evl, _, _ = parsed[run]
        c, mk = COLORS[run], ps.GATE_STYLES[LABELS[run]][1]
        ax.plot([t[2] for t in tr], ps.roll([t[1] for t in tr], 20), color=c,
                linestyle="-", linewidth=ps.LINE_W, label=LABELS[run])
        ax.plot([t[0] for t in evl], [t[1] for t in evl], color=c,
                linestyle="--", linewidth=ps.LINE_W, marker=mk,
                markersize=ps.MARKER_SIZE * 1.15)
        mel = min(evl, key=lambda t: t[1])
        ps.star(ax, mel[0], mel[1], c)
    minLines = "\n".join(f"{LABELS[r]} {min(t[1] for t in parsed[r][2]):.3f}"
                         for r in RUNS)
    ps.annot(ax, minLines, (0.98, 0.97), xytext=(0.98, 0.97),
             textcoords="axes fraction", ha="right", va="top", color=ps.TEXT)
    ps.style(ax, xlabel="Epochs", ylabel="Loss")
    ps.figureTitle(ax, f"{MODEL} \u00b7 SFT LOSS VS EPOCHS", center=False)
    ps.legendBelow(fig, ax, ncol=4, pad=0.27,
                   title="solid train (mean20) \u00b7 dashed eval")
    ps.save(fig, OUT / (outPrefix + "loss-vs-epochs.png"))
    print(f"saved {outPrefix}loss-vs-epochs.png", flush=True)

    # (3) best eval-F1 vs train rows, log-scale x, log-linear fit on first three
    xs3 = [math.log10(NROWS[r]) for r in RUNS[:3]]
    ys3 = [parsed[r][3][1] for r in RUNS[:3]]
    n = len(xs3)
    sx, sy = sum(xs3), sum(ys3)
    sxx = sum(x * x for x in xs3)
    sxy = sum(x * y for x, y in zip(xs3, ys3))
    b = (n * sxy - sx * sy) / (n * sxx - sx * sx)
    a = (sy - b * sx) / n
    print(f"trend: F1 = {a:.4f} + {b:.4f}*log10(N)", flush=True)
    champ = max(RUNS, key=lambda r: parsed[r][3][1])
    fig, (ax,) = ps.newFigure()
    xg = np.logspace(math.log10(min(NROWS.values())) * 0.995,
                     math.log10(max(NROWS.values())) * 1.002, 200)
    ax.plot(xg, [a + b * math.log10(v) for v in xg], linestyle="--",
            linewidth=ps.FIT_W, alpha=0.6, color=ps.NEUTRAL, label="log-linear fit (0.5-0.7)")
    lo = min(NROWS[r] for r in RUNS[:3])
    xe2 = [v for v in xg if v < lo]
    ax.plot(xe2, [a + b * math.log10(v) for v in xe2], linestyle=":",
            linewidth=ps.FIT_W, alpha=0.35, color=ps.NEUTRAL)
    for run in RUNS:
        x, y = NROWS[run], parsed[run][3][1]
        ax.plot(x, y, marker="o", markersize=ps.msize(1.7), color=COLORS[run],
                label=LABELS[run])
    ps.star(ax, NROWS[champ], parsed[champ][3][1], ps.KEEP)
    ax.set_xscale("log")
    ps.style(ax, xlabel="Train rows",
             ylabel="Macro-F1")
    pointLines = "\n".join(f"{LABELS[r]} {parsed[r][3][1]:.3f}" for r in RUNS)
    ps.annot(ax, pointLines + f"\nF1 = {a:.3f} {b:+.3f} log10(N)",
             (0.02, 0.04), xytext=(0.02, 0.04),
             textcoords="axes fraction", ha="left", va="bottom", color=ps.TEXT)
    ax.grid(True, which="both", axis="y", alpha=ps.GRID_ALPHA, color=ps.GRID)
    ps.figureTitle(ax, f"{MODEL} \u00b7 BEST-F1 VS TRAIN ROWS", center=False)
    ps.legendBelow(fig, ax, ncol=2, pad=0.22)
    ps.save(fig, OUT / (outPrefix + "scaling-f1.png"))
    print(f"saved {outPrefix}scaling-f1.png", flush=True)


    # (4) combined loss + F1 on one double canvas
    fig, (axl, axf) = ps.newFigure(2)
    for run in RUNS:
        tr, evf, evl, best, _ = parsed[run]
        c, mk = COLORS[run], ps.GATE_STYLES[LABELS[run]][1]
        axl.plot([t[2] for t in tr], ps.roll([t[1] for t in tr], 20), color=c,
                 linestyle="-", linewidth=ps.LINE_W, label=LABELS[run])
        axl.plot([t[0] for t in evl], [t[1] for t in evl], color=c,
                 linestyle="--", linewidth=ps.LINE_W, marker=mk,
                 markersize=ps.MARKER_SIZE * 1.15)
        mel = min(evl, key=lambda t: t[1])
        ps.star(axl, mel[0], mel[1], c)
        xs, ys = zip(*evf)
        ps.f1Panel(axf, xs, ys, c,
                   linestyle=ps.GATE_STYLES[LABELS[run]][0], marker=mk)
        ps.star(axf, best[0], best[1], c)
    allMin = min((t for r in RUNS for t in parsed[r][2]), key=lambda t: t[1])
    ps.annotBest(axl, allMin[0], allMin[1], f"min eval {allMin[1]:.4f}",
                 color=ps.TEXT, mode="minimum")
    allBest = max((parsed[r][3] for r in RUNS), key=lambda t: t[1])
    ps.annotBest(axf, allBest[0], allBest[1], f"best {allBest[1]:.4f}",
                 color=ps.TEXT, mode="best")
    ps.style(axl, xlabel="Epochs", ylabel="Loss")
    ps.sectionLabel(axl, "LOSS VS EPOCHS")
    ps.sectionLabel(axf, "MACRO-F1 VS STEPS")
    ps.figureTitle(fig, f"{MODEL} \u00b7 SFT LOSS AND F1", center=True)
    ps.legendBelow(fig, axl, ncol=2, pad=0.17,
                   title="solid train (mean20) \u00b7 dashed eval")
    ps.save(fig, OUT / (outPrefix + "loss-f1.png"))
    print(f"saved {outPrefix}loss-f1.png", flush=True)


if __name__ == "__main__":
    main()
