"""Figures and tables from runs/results.jsonl -> docs/RESULTS.md and docs/*.png.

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


def load(runs: Path) -> list[dict]:
    return [json.loads(l) for l in (runs / "results.jsonl").read_text().splitlines() if l.strip()]


def style(ax, grid="y"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#c2c2c2")
    ax.tick_params(colors=INK2, labelsize=9)
    if grid:
        getattr(ax, f"{grid}axis").grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def plain_log_y(ax):
    from matplotlib.ticker import FuncFormatter, NullFormatter
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_formatter(FuncFormatter(lambda v, _: f"{v:g}" if str(int(v))[0] in "2345" else ""))


def fmt(x, nd=1):
    return "-" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{nd}f}"


def row(r):
    te, sh = r["test"], r["shift"]
    s = te["safety"]
    return (f"| {r['name']} | {fmt(te['mae'])} | {fmt(te['rmse'])} | {fmt(te['game3'])} | {fmt(sh['mae'])} | "
            f"{fmt(100 * s['level_accuracy'])} % | {fmt(None if s['overcrowded_recall'] is None else 100 * s['overcrowded_recall'])} % "
            f"| {s['overcrowded_called_safe']} |")


HEAD = ("| run | test MAE | test RMSE | GAME(3) | new-site MAE | zone level accuracy | overcrowded zones caught "
        "| overcrowded called SAFE |\n|---|---|---|---|---|---|---|---|")


def main(argv=None) -> int:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="docs")
    a = ap.parse_args(argv)
    R = load(Path(a.runs))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    by = defaultdict(list)
    for r in R:
        by[r["group"]].append(r)
    md = ["# P17 results (synthetic crowds)", "",
          "All numbers: `python run_experiments.py --groups all` on the synthetic dataset "
          "(400 train / 80 val / 120 test images, 80 images of an unseen site). MAE and RMSE are in people per image "
          f"(test images hold {R[0]['test']['mean_count']:.0f} annotated people on average); GAME(3) adds up the count "
          "errors of 64 cells, so it also punishes density in the wrong place. Zone levels are scored on every 3 m x 3 m "
          "zone that is at least half visible.", ""]

    # ---------------------------------------------------------------- lr sweep
    if by["lr_sweep"]:
        fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=130)
        md += ["## 1. Learning rate x optimizer (frozen MobileNetV3, 25 epochs, 2 seeds)", "",
               "| optimizer | " + " | ".join(f"LR {lr:g}" for lr in sorted({r['config']['lr'] for r in by['lr_sweep']},
                                                                              reverse=True)) + " |",
               "|---|" + "---|" * len({r['config']['lr'] for r in by['lr_sweep']})]
        lrs = sorted({r["config"]["lr"] for r in by["lr_sweep"]}, reverse=True)
        for c, opt in enumerate(("sgd", "adam", "adamw")):
            rs = [r for r in by["lr_sweep"] if r["config"]["optimizer"] == opt]
            if not rs:
                continue
            mean_v, mean_t = [], []
            for lr in lrs:
                v = [r["history"]["best_val_mae"] for r in rs if r["config"]["lr"] == lr]
                t = [r["test"]["mae"] for r in rs if r["config"]["lr"] == lr]
                mean_v.append(np.mean(v) if v else np.nan)
                mean_t.append(np.mean(t) if t else np.nan)
            ax.plot(lrs, mean_t, color=PAL[c], lw=2, marker="o", ms=7, label={"sgd": "SGD", "adam": "Adam", "adamw": "AdamW"}[opt])
            md.append(f"| {opt} | " + " | ".join(fmt(x) for x in mean_t) + " |")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("learning rate", color=INK2)
        ax.set_ylabel("test MAE (people per image, log)", color=INK2)
        plain_log_y(ax)
        ax.set_title("Learning rate decides more than the optimizer", fontsize=10, loc="left", color=INK)
        style(ax)
        ax.legend(frameon=False, fontsize=9)
        fig.tight_layout()
        fig.savefig(out / "lr_sweep.png")
        plt.close(fig)
        md += ["", "Test MAE, mean of 2 seeds. ![lr sweep](lr_sweep.png)", ""]
        # curves for adam
        fig, ax = plt.subplots(figsize=(7.5, 3.8), dpi=130)
        sel = [r for r in by["lr_sweep"] if r["config"]["optimizer"] == "adam" and r["config"]["seed"] == 0]
        sel.sort(key=lambda r: r["config"]["lr"])
        pick = [sel[i] for i in np.linspace(0, len(sel) - 1, min(4, len(sel))).astype(int)] if sel else []
        for c, r in enumerate(pick):
            ax.plot(range(1, len(r["history"]["val_mae"]) + 1), r["history"]["val_mae"], color=PAL[c], lw=2,
                    label=f"Adam, LR {r['config']['lr']:g}")
        ax.set_yscale("log")
        ax.set_xlabel("epoch", color=INK2)
        ax.set_ylabel("validation MAE (log)", color=INK2)
        plain_log_y(ax)
        ax.set_title("Training curves", fontsize=10, loc="left", color=INK)
        style(ax)
        ax.legend(frameon=False, fontsize=8)
        fig.tight_layout()
        fig.savefig(out / "training_curves.png")
        plt.close(fig)
        md += ["![training curves](training_curves.png)", ""]

    # ---------------------------------------------------------------- models
    comp = []
    for r in by["classical"]:
        comp.append((r["name"], r))
    best_bb = {}
    for r in by["backbones"]:
        bb = r["backbone"]
        if bb not in best_bb or r.get("history", {}).get("best_val_mae", 1e9) < best_bb[bb].get("history", {}).get("best_val_mae", 1e9):
            best_bb[bb] = r
    for bb, r in best_bb.items():
        comp.append((bb if bb != "scratch" else "small CNN from scratch", r))
    if comp:
        md += ["## 2. Models: classical baselines, four pretrained backbones (best LR of 3 on validation), and a CNN "
               "trained from scratch", "", HEAD.replace("| run |", "| model |")]
        for name, r in comp:
            extra = r.get("decoder_params") or r.get("params")
            md.append(row({**r, "name": f"{name} (LR {r['config']['lr']:g})" if r.get("config") else name}))
        fig, ax = plt.subplots(figsize=(8.5, 4.2), dpi=130)
        names = [n.replace("_large_100", "").replace("texture_perspective", "texture + perspective")
                 .replace("small CNN from scratch", "from scratch") for n, _ in comp]
        x = np.arange(len(comp))
        ax.bar(x - 0.2, [r["test"]["mae"] for _, r in comp], 0.38, color=PAL[0], label="test (same sites)")
        ax.bar(x + 0.2, [r["shift"]["mae"] for _, r in comp], 0.38, color=PAL[1], label="new site")
        for xi, (_, r) in zip(x, comp):
            ax.text(xi - 0.2, r["test"]["mae"], f"{r['test']['mae']:.0f}", ha="center", va="bottom", fontsize=8, color=INK)
            ax.text(xi + 0.2, r["shift"]["mae"], f"{r['shift']['mae']:.0f}", ha="center", va="bottom", fontsize=8, color=INK)
        ax.set_xticks(x, names, rotation=20, ha="right")
        ax.set_ylabel("MAE (people per image)", color=INK2)
        ax.set_title("Counting error by model", fontsize=10, loc="left", color=INK)
        style(ax)
        ax.legend(frameon=False, fontsize=9)
        fig.tight_layout()
        fig.savefig(out / "models.png")
        plt.close(fig)
        md += ["", "![models](models.png)", "", "All backbone runs:", "", HEAD]
        md += [row(r) for r in by["backbones"]]
        md.append("")

    for g, title in (("kernels", "## 3. Ground-truth density kernel (frozen MobileNetV3, Adam 1e-3)"),
                     ("target_scale", "## 4. Density scale factor x optimizer"),
                     ("loss_schedule", "## 5. Loss, LR schedule and decoder width"),
                     ("finetune", "## 6. Frozen backbone vs fine-tuning its last third")):
        if by[g]:
            md += [title, "", HEAD] + [row(r) for r in by[g]] + [""]
    if by["kernels"]:
        fig, ax = plt.subplots(figsize=(7, 3.8), dpi=130)
        rs = by["kernels"]
        x = np.arange(len(rs))
        ax.bar(x - 0.2, [r["test"]["mae"] for r in rs], 0.38, color=PAL[0], label="MAE (count)")
        ax.bar(x + 0.2, [r["test"]["game3"] for r in rs], 0.38, color=PAL[1], label="GAME(3) (count + place)")
        ax.set_xticks(x, [r["name"].replace("_s", " sigma ") for r in rs])
        ax.set_title("Ground-truth kernel: count vs localisation", fontsize=10, loc="left", color=INK)
        style(ax)
        ax.legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2)
        fig.tight_layout()
        fig.savefig(out / "kernels.png")
        plt.close(fig)
        md += ["![kernels](kernels.png)", ""]
    if by["target_scale"]:
        fig, ax = plt.subplots(figsize=(6.5, 3.8), dpi=130)
        for c, opt in enumerate(("sgd", "adam")):
            rs = sorted([r for r in by["target_scale"] if r["config"]["optimizer"] == opt],
                        key=lambda r: r["config"]["target_scale"])
            ax.plot([r["config"]["target_scale"] for r in rs], [r["test"]["mae"] for r in rs], color=PAL[c], lw=2,
                    marker="o", ms=7, label={"sgd": "SGD", "adam": "Adam"}[opt])
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("density scale factor", color=INK2)
        ax.set_ylabel("test MAE (log)", color=INK2)
        plain_log_y(ax)
        ax.set_title("Density scale factor: best at 100 for both optimizers", fontsize=10, loc="left", color=INK)
        style(ax)
        ax.legend(frameon=False, fontsize=9)
        fig.tight_layout()
        fig.savefig(out / "target_scale.png")
        plt.close(fig)
        md += ["![target scale](target_scale.png)", ""]

    # ---------------------------------------------------------------- safety of the best model
    cands = [r for r in R if r["group"] in ("lr_sweep", "backbones", "finetune") and "history" in r]
    if cands:
        best = min(cands, key=lambda r: r["history"]["best_val_mae"])
        conf = np.array(best["test"]["safety"]["confusion"])
        md += [f"## 7. Safety levels of the best run on validation ({best['group']}/{best['name']})", "",
               "Zones (3 m x 3 m) on the 120 test images, true level (rows) vs estimated level (columns):", "",
               "| true \\ estimated | SAFE | CAUTION | OVERCROWDED |", "|---|---|---|---|"]
        for i, nm in enumerate(("SAFE", "CAUTION", "OVERCROWDED")):
            md.append(f"| {nm} | " + " | ".join(str(v) for v in conf[i]) + " |")
        md.append("")
        pc, tc = np.array(best["test"]["pred_counts"]), np.array(best["test"]["true_counts"])
        fig, ax = plt.subplots(figsize=(4.6, 4.4), dpi=130)
        ax.scatter(tc, pc, s=18, color=PAL[0], edgecolors="white", linewidths=0.6)
        mx = max(tc.max(), pc.max()) * 1.05
        ax.plot([0, mx], [0, mx], color="#c2c2c2", lw=1)
        ax.set_xlabel("true count", color=INK2)
        ax.set_ylabel("estimated count", color=INK2)
        ax.set_title("Test images: estimated vs true", fontsize=10, loc="left", color=INK)
        style(ax, grid=None)
        fig.tight_layout()
        fig.savefig(out / "pred_vs_true.png")
        plt.close(fig)
        md += ["![predicted vs true](pred_vs_true.png)", ""]
    (out / "RESULTS.md").write_text("\n".join(md) + "\n")
    print(f"wrote {out / 'RESULTS.md'} and figures")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
