"""Figures and tables from runs/results.jsonl (+ docs/analysis.json) -> docs/RESULTS.md and docs/*.png.

    python report.py --runs runs --out docs
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

PAL = ["#257de0", "#f47230", "#00b894", "#f2a600"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
METHODS = ("deepfakes", "faceswap", "face2face", "neuraltextures")


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#c2c2c2")
    ax.tick_params(colors=INK2, labelsize=9)
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def f3(x):
    return "-" if x is None or not np.isfinite(x) else f"{x:.3f}"


HEAD = ("| run | frame AUC | video AUC | video accuracy | " + " | ".join(METHODS) +
        " | video AUC after JPEG q35 |\n|---|---|---|---|" + "---|" * len(METHODS) + "---|")


def row(r, name=None):
    te, lq = r["test"], r["test_lq"]
    return (f"| {name or r['name']} | {f3(te['frame_auc'])} | {f3(te['video_auc_mean'])} | {f3(te['video_acc_mean'])} | "
            + " | ".join(f3(te.get(f"video_auc_{m}")) for m in METHODS) + f" | {f3(lq['video_auc_mean'])} |")


def plot_aggregation(A: dict, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ks = (1, 2, 4, 6, 10)
    ag = A["aggregation"]
    mean = [ag[f"mean|{k}"]["auc"] for k in ks]
    med = [ag[f"median|{k}"]["auc"] for k in ks]
    vote = [ag[f"vote|{k}"]["auc"] for k in ks]
    fig, ax = plt.subplots(figsize=(6.5, 3.8), dpi=130)
    same = max(abs(a - b) for a, b in zip(mean, med)) < 0.002
    series = [(mean, "mean and median P(fake)" if same else "mean P(fake)")] + ([] if same else [(med, "median")]) + \
        [(vote, "majority vote")]
    for c, (ys, lab) in enumerate(series):
        ax.plot(ks, ys, color=PAL[c], lw=2, marker="o", ms=7)
        ax.text(10.3, ys[-1] - (0.004 if lab == "majority vote" else -0.002), lab, fontsize=9, va="center", color=INK)
    ax.set_xlim(0.5, 14.5)
    ax.set_xlabel("frames per video", color=INK2)
    ax.set_ylabel("video-level AUC", color=INK2)
    ax.set_title("From frames to a video verdict (test set)", fontsize=10, loc="left", color=INK)
    style(ax)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main(argv=None) -> int:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="docs")
    a = ap.parse_args(argv)
    R = [json.loads(l) for l in (Path(a.runs) / "results.jsonl").read_text().splitlines() if l.strip()]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    by = defaultdict(list)
    for r in R:
        by[r["group"]].append(r)
    md = ["# P15 results (synthetic faces)", "",
          "Test set: 24 unseen identities, each with 1 real and 4 manipulated videos of 10 frames (120 videos, "
          "1 200 face crops). Per-method columns are video-level AUCs of that method's fakes against the real videos. "
          "The last column re-scores the same videos after heavy JPEG re-compression (quality 35, like FF++ c40).", ""]
    if by["lr_sweep"]:
        lrs = sorted({r["config"]["lr"] for r in by["lr_sweep"]}, reverse=True)
        md += ["## 1. Frozen backbone, linear head: learning rate x optimizer (2 seeds)", "",
               "| optimizer | " + " | ".join(f"LR {lr:g}" for lr in lrs) + " |", "|---|" + "---|" * len(lrs)]
        fig, ax = plt.subplots(figsize=(7.2, 4), dpi=130)
        for c, opt in enumerate(("sgd", "adam", "adamw")):
            ys = [np.mean([r["test"]["video_auc_mean"] for r in by["lr_sweep"]
                           if r["config"]["optimizer"] == opt and r["config"]["lr"] == lr]) for lr in lrs]
            ax.plot(lrs, ys, color=PAL[c], lw=2, marker="o" if opt != "adamw" else "s", ms=7 if opt != "adamw" else 5,
                    ls="--" if opt == "adamw" else "-", label={"sgd": "SGD", "adam": "Adam", "adamw": "AdamW (same as Adam below 0.03)"}[opt])
            md.append(f"| {opt} | " + " | ".join(f3(y) for y in ys) + " |")
        ax.set_xscale("log")
        ax.set_xlabel("learning rate", color=INK2)
        ax.set_ylabel("test video AUC", color=INK2)
        ax.set_title("Frozen features + linear head", fontsize=10, loc="left", color=INK)
        style(ax)
        ax.legend(frameon=False, fontsize=9)
        fig.tight_layout()
        fig.savefig(out / "lr_sweep_frozen.png")
        plt.close(fig)
        md += ["", "Test video AUC (mean of 2 seeds). ![frozen LR sweep](lr_sweep_frozen.png)", ""]
    if by["finetune_lr"]:
        rs = sorted(by["finetune_lr"], key=lambda r: r["config"]["lr"])
        md += ["## 2. Fine-tuning the last third of MobileNetV3: learning rate (Adam, 6 epochs)", "", HEAD]
        md += [row(r) for r in rs] + [""]
        fig, ax = plt.subplots(figsize=(6.5, 3.8), dpi=130)
        x = [r["config"]["lr"] for r in rs]
        ax.plot(x, [r["test"]["video_auc_mean"] for r in rs], color=PAL[0], lw=2, marker="o", ms=7, label="video AUC")
        ax.plot(x, [r["test"]["frame_auc"] for r in rs], color=PAL[1], lw=2, marker="o", ms=7, label="frame AUC")
        if by["lr_sweep"]:
            fr = max(np.mean([q["test"]["video_auc_mean"] for q in by["lr_sweep"] if q["config"]["lr"] == r["config"]["lr"]
                              and q["config"]["optimizer"] == r["config"]["optimizer"]]) for r in by["lr_sweep"])
            ax.axhline(fr, color="#c2c2c2", lw=1, ls="--")
            ax.text(x[0], fr, " best frozen (video)", fontsize=8, color=INK2, va="bottom")
        ax.set_xscale("log")
        ax.set_xlabel("learning rate (head; backbone gets 1/10)", color=INK2)
        ax.set_ylabel("test AUC", color=INK2)
        ax.set_title("Fine-tuning: the learning rate matters", fontsize=10, loc="left", color=INK)
        style(ax)
        ax.legend(frameon=False, fontsize=9)
        fig.tight_layout()
        fig.savefig(out / "finetune_lr.png")
        plt.close(fig)
        md += ["![fine-tune LR](finetune_lr.png)", ""]
    for g, title in (("depth", "## 3. How much of the backbone to train (best LR)"),
                     ("backbones", "## 4. Backbones (partial fine-tuning, best LR)"),
                     ("training_fakes", "## 5. What the fakes in training are: real manipulations, self-blended images (SBI), or both"),
                     ("compression", "## 7. JPEG re-compression augmentation (off here; on in every other run)")):
        if by[g]:
            md += [title, "", HEAD] + [row(r) for r in by[g]] + [""]
    if by["leave_one_out"]:
        ref = max(by["finetune_lr"], key=lambda r: r["history"]["best_val_video_auc"]) if by["finetune_lr"] else None
        sbi = next((r for r in by["training_fakes"] if r["name"] == "fakes_sbi"), None)
        md += ["## 6. Generalisation to a manipulation never seen in training", "",
               "| held-out method | trained on the other three | trained on all four | trained on SBI only (no fakes) |",
               "|---|---|---|---|"]
        held, a3, a4, s1 = [], [], [], []
        for r in by["leave_one_out"]:
            m = r["held_out"]
            held.append(m)
            a3.append(r["test"][f"video_auc_{m}"])
            a4.append(ref["test"][f"video_auc_{m}"] if ref else np.nan)
            s1.append(sbi["test"][f"video_auc_{m}"] if sbi else np.nan)
            md.append(f"| {m} | {f3(a3[-1])} | {f3(a4[-1])} | {f3(s1[-1])} |")
        md.append("")
        fig, ax = plt.subplots(figsize=(7.5, 4), dpi=130)
        x = np.arange(len(held))
        for k, (vals, lab) in enumerate(((a4, "all four in training"), (a3, "held out of training"),
                                         (s1, "SBI only (no real fakes)"))):
            ax.bar(x + (k - 1) * 0.27, vals, 0.25, color=PAL[k], label=lab)
        ax.axhline(0.5, color="#c2c2c2", lw=1)
        ax.set_xticks(x, held)
        ax.set_ylim(0.3, 1.02)
        ax.set_ylabel("video AUC on that method", color=INK2)
        ax.set_title("Detecting a manipulation the model has never seen", fontsize=10, loc="left", color=INK)
        style(ax)
        ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3)
        fig.tight_layout()
        fig.savefig(out / "leave_one_out.png")
        plt.close(fig)
        md += ["![leave one out](leave_one_out.png)", ""]
    an = Path(a.out) / "analysis.json"
    if an.exists():
        A = json.loads(an.read_text())
        plot_aggregation(A, out / "aggregation.png")
        md += ["## 8. From frames to a video verdict, and where the model looks (exported model)", "",
               "| frames per video | mean P(fake) | median | majority vote |", "|---|---|---|---|"]
        for k in (1, 2, 4, 6, 10):
            md.append(f"| {k} | " + " | ".join(f3(A['aggregation'][f'{h}|{k}']['auc']) for h in ("mean", "median", "vote"))
                      + " |")
        md += ["", "Video AUC; random frames, 20 draws. ![aggregation](aggregation.png)", "",
               "| method | Grad-CAM peak inside the true mask | occlusion peak inside | chance (mask share of the crop) |",
               "|---|---|---|---|"]
        for m, v in A["pointing_game"].items():
            md.append(f"| {m} | {100 * v['grad_cam']['hit_rate']:.0f} % | {100 * v['occlusion']['hit_rate']:.0f} % | "
                      f"{100 * v['grad_cam']['chance']:.0f} % |")
        md += ["", "![explanations](explain_examples.jpg)", ""]
    (out / "RESULTS.md").write_text("\n".join(md) + "\n")
    print(f"wrote {out / 'RESULTS.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
