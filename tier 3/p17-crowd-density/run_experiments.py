"""Run the experiment groups and export the final model.

    python run_experiments.py --data data/synth --groups all                       # ~1.5 h on a laptop CPU
    python run_experiments.py --data data/synth --groups lr_sweep backbones        # some groups
    python run_experiments.py --data data/synth --export                           # train + save runs/best_model.pt
    python run_experiments.py --data data/synth --scale tiny --groups all          # 2-minute smoke test

Results are appended to runs/results.jsonl (finished runs are skipped when re-run, so it can be resumed).
On Colab/Kaggle with ShanghaiTech the notebook calls the same functions.
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path

import torch

from crowdsafe import engine as E
from crowdsafe import experiments as X
from crowdsafe.models import DensityNet


def best_lr(results: Path, optimizer: str = "adam", default: float = 1e-3) -> float:
    """The LR with the lowest mean validation MAE in the lr_sweep group."""
    if not results.exists():
        return default
    by = {}
    for r in map(json.loads, results.read_text().splitlines()):
        if r.get("group") == "lr_sweep" and r["config"]["optimizer"] == optimizer:
            by.setdefault(r["config"]["lr"], []).append(r["history"]["best_val_mae"])
    if not by:
        return default
    return min(by, key=lambda k: sum(by[k]) / len(by[k]))


def export(ctx: X.Context, out: Path, backbone: str, lr: float, epochs: int, log=print) -> Path:
    cfg = replace(X.BASE, lr=lr, epochs=epochs)
    res, dec = X.run_cached(ctx, backbone, cfg, return_model=True, log=log)
    net = DensityNet(backbone)
    net.decoder.load_state_dict(dec.state_dict())
    path = out / "best_model.pt"
    torch.save({"backbone": backbone, "width": cfg.width, "target_scale": cfg.target_scale, "lr": lr,
                "state_dict": net.state_dict(), "test": {k: res["test"][k] for k in ("mae", "rmse", "game3")},
                "shift": {k: res["shift"][k] for k in ("mae", "rmse", "game3")}}, path)
    log(f"exported {path}: test MAE {res['test']['mae']:.2f}, shift MAE {res['shift']['mae']:.2f}")
    return path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/synth")
    ap.add_argument("--cache", default="data")
    ap.add_argument("--out", default="runs")
    ap.add_argument("--groups", nargs="*", default=[])
    ap.add_argument("--scale", default="full", choices=("full", "tiny"))
    ap.add_argument("--export", action="store_true", help="train the final model and save out/best_model.pt")
    ap.add_argument("--export-backbone", default="mobilenetv3_large_100")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args(argv)
    X.set_threads(a.threads)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    results = out / "results.jsonl"
    ctx = X.Context(a.data, a.cache, a.scale)
    groups = list(X.GROUPS) if a.groups == ["all"] else a.groups
    done = X.done_names(results)
    for g in groups:
        runs = X.group_runs(g, a.scale)
        print(f"[{g}] {len(runs)} runs")
        for r in runs:
            if (g, r["name"]) in done:
                continue
            t0 = time.time()
            rec = X.execute(ctx, g, r, log=print if a.verbose else None)
            X.append(results, rec)
            te, sh = rec["test"], rec["shift"]
            print(f"  {r['name']:28s} test MAE {te['mae']:7.2f} RMSE {te['rmse']:7.2f} GAME3 {te['game3']:7.1f} | "
                  f"shift MAE {sh['mae']:7.2f} | zones {te['safety']['level_accuracy']:.3f} | {time.time() - t0:5.0f} s",
                  flush=True)
    if a.export:
        lr = best_lr(results)
        export(ctx, out, a.export_backbone, lr, 2 if a.scale == "tiny" else X.BASE.epochs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
