"""Run the experiment groups (results appended to runs/results.jsonl; finished runs are skipped on a re-run).

    python run_experiments.py --data data/synth --groups all        # ~1.5 h on a laptop CPU, ~15 min on a T4
    python run_experiments.py --data data/synth --groups lr_sweep finetune_lr
    python run_experiments.py --data data/synth --scale tiny --groups all     # 3-minute smoke test
    python run_experiments.py --data data/synth --export samples/best_model_local.pt   # copy the best model

Each fine-tuning run also saves its weights in runs/checkpoints/<name>.pt (half precision).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from fakeface import experiments as X


def save_ckpt(net, cfg, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sd = {k: (v.half() if v.is_floating_point() else v) for k, v in net.state_dict().items()}
    torch.save({"backbone": net.name, "size": cfg.size, "state_dict": sd}, path)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/synth")
    ap.add_argument("--out", default="runs")
    ap.add_argument("--groups", nargs="*", default=[])
    ap.add_argument("--scale", default="full", choices=("full", "tiny"))
    ap.add_argument("--export", help="copy the run with the best validation video AUC to this path")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args(argv)
    if a.threads:
        torch.set_num_threads(a.threads)
    out = Path(a.out)
    results = out / "results.jsonl"
    ctx = X.Context(a.data, a.scale)
    groups = list(X.GROUPS) if a.groups == ["all"] else a.groups
    for g in groups:
        runs = X.group_runs(g, results, a.scale)
        print(f"[{g}] {len(runs)} runs", flush=True)
        fin = X.done(results)
        for r in runs:
            if (g, r["name"]) in fin:
                continue
            t0 = time.time()
            if r["kind"] == "train":
                res, net = X.run_train(ctx, r["backbone"], r["cfg"], log=print if a.verbose else None, return_model=True)
                rec = {"group": g, "name": r["name"], "backbone": r["backbone"], "held_out": r.get("held_out"),
                       "config": X.E.config_dict(r["cfg"]), **res}
                save_ckpt(net, r["cfg"], out / "checkpoints" / f"{g}__{r['name']}.pt")
            else:
                rec = X.execute(ctx, g, r)
            X.append(results, rec)
            te, lq = rec["test"], rec["test_lq"]
            extra = f" | held-out {r['held_out']} AUC {te['video_auc_' + r['held_out']]:.3f}" if r.get("held_out") else ""
            print(f"  {r['name']:26s} frame AUC {te['frame_auc']:.3f} video AUC {te['video_auc_mean']:.3f} "
                  f"acc {te['video_acc_mean']:.3f} | c40 video AUC {lq['video_auc_mean']:.3f}{extra} "
                  f"| {time.time() - t0:5.0f} s", flush=True)
    if a.export:
        best = None
        for r in map(json.loads, results.read_text().splitlines()):
            ck = out / "checkpoints" / f"{r['group']}__{r['name']}.pt"
            if ck.exists() and r.get("held_out") is None:
                v = r["history"]["best_val_video_auc"]
                if best is None or v > best[0]:
                    best = (v, ck, r)
        if best is None:
            raise SystemExit("no fine-tuned checkpoint found")
        Path(a.export).parent.mkdir(parents=True, exist_ok=True)
        ck = torch.load(best[1], weights_only=False)
        ck["run"] = {"group": best[2]["group"], "name": best[2]["name"], "val_video_auc": best[0],
                     "test_video_auc": best[2]["test"]["video_auc_mean"]}
        torch.save(ck, a.export)
        print(f"exported {best[2]['group']}/{best[2]['name']} (validation video AUC {best[0]:.3f}) -> {a.export}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
