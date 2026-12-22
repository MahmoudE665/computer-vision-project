"""Analysis of the exported model: frame -> video aggregation, and where it looks (Grad-CAM, occlusion).

    python analysis.py --data data/synth --model samples/best_model_local.pt --out docs

Writes docs/analysis.json and docs/aggregation.png, docs/explain_examples.jpg:
  aggregation   video AUC / accuracy with 1, 2, 4, 6 or 10 frames per video, by mean, median or majority vote
                (random frames, averaged over 20 draws)
  pointing game Grad-CAM's and the occlusion map's hottest point inside the true manipulation mask? (40 test
                fakes per method; chance = the mask's share of the crop)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from detect_video import load_model
from fakeface import engine as E
from fakeface.data import load_crops, read_manifest
from fakeface.explain import grad_cam, heat_overlay, occlusion, pointing_game
from fakeface.manipulate import METHODS



def aggregation(rows, p, ks=(1, 2, 4, 6, 10), draws: int = 20) -> dict:
    res = {}
    for how in ("mean", "median", "vote"):
        for k in ks:
            aucs, accs = [], []
            for d in range(draws if k < 10 else 1):
                rng = np.random.default_rng(d)
                _, lab, _, sc = E.video_scores(rows, p, how, k=k, rng=rng)
                aucs.append(E.auc(lab, sc))
                accs.append(float(((sc > 0.5) == lab).mean()))
            res[f"{how}|{k}"] = {"auc": float(np.mean(aucs)), "acc": float(np.mean(accs))}
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/synth")
    ap.add_argument("--model", default="samples/best_model_local.pt")
    ap.add_argument("--out", default="docs")
    ap.add_argument("--per-method", type=int, default=40)
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    net, size, _ = load_model(a.model)
    root = Path(a.data)
    rows = [r for r in read_manifest(root / "manifest.csv") if r["split"] == "test"]
    imgs = E.resize_all(load_crops(root, rows), size)
    p = E.predict(net, imgs)
    res = {"metrics": E.frame_and_video_metrics(rows, p), "aggregation": aggregation(rows, p)}

    # a decision threshold chosen on VALIDATION videos (best balanced accuracy of the mean P(fake)), stored in
    # the model file so detect_video.py uses it; then scored on test
    vrows = [r for r in read_manifest(root / "manifest.csv") if r["split"] == "val"]
    pv = E.predict(net, E.resize_all(load_crops(root, vrows), size))
    _, vl, _, vs = E.video_scores(vrows, pv, "mean")
    cands = np.unique(np.concatenate([vs, [0.5]]))
    bal = [0.5 * ((vs[vl == 0] < t).mean() + (vs[vl == 1] >= t).mean()) for t in cands]
    thr = float(np.median(cands[np.isclose(bal, max(bal))]))      # middle of the best plateau
    _, tl, _, ts = E.video_scores(rows, p, "mean")
    res["threshold"] = {"value": thr, "val_balanced_acc": float(max(bal)),
                        "test_acc_at_0.5": float(((ts >= 0.5) == tl).mean()),
                        "test_acc_at_threshold": float(((ts >= thr) == tl).mean()),
                        "test_balanced_acc_at_threshold": float(0.5 * ((ts[tl == 0] < thr).mean() + (ts[tl == 1] >= thr).mean()))}
    import torch
    ck = torch.load(a.model, map_location="cpu", weights_only=False)
    ck["threshold"] = thr
    torch.save(ck, a.model)

    # explanations against the true masks
    rng = np.random.default_rng(0)
    pg = {}
    examples = []
    for m in METHODS:
        idx = [i for i, r in enumerate(rows) if r["method"] == m and r["mask"]]
        pick = rng.choice(idx, min(a.per_method, len(idx)), replace=False)
        cams, occs, masks = [], [], []
        for j, i in enumerate(pick):
            mk = cv2.imread(str(root / rows[i]["mask"]), cv2.IMREAD_GRAYSCALE)
            mk = cv2.resize(mk, (size, size), interpolation=cv2.INTER_NEAREST)
            cams.append(grad_cam(net, imgs[i]))
            occs.append(occlusion(net, imgs[i]))
            masks.append(mk)
            if j == 0:
                examples.append((m, imgs[i], mk, cams[-1], occs[-1], float(p[i])))
        pg[m] = {"grad_cam": pointing_game(cams, masks), "occlusion": pointing_game(occs, masks)}
    res["pointing_game"] = pg
    (out / "analysis.json").write_text(json.dumps(res, indent=1))

    # figure: examples (crop | true mask | Grad-CAM | occlusion)
    rows_img = []
    for m, im, mk, cam, occ, pr in examples:
        S = 192
        tiles = [cv2.resize(im, (S, S)), cv2.resize(np.dstack([mk] * 3), (S, S)),
                 cv2.resize(heat_overlay(im, cam), (S, S)), cv2.resize(heat_overlay(im, np.clip(occ, 0, None)), (S, S))]
        bar = np.full((26, S * 4, 3), 255, np.uint8)
        cv2.putText(bar, f"{m}: P(fake) {pr:.2f}   |   true mask   |   Grad-CAM   |   occlusion", (6, 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (25, 25, 25), 1, cv2.LINE_AA)
        rows_img.append(np.vstack([bar, np.hstack(tiles)]))
    cv2.imwrite(str(out / "explain_examples.jpg"), np.vstack(rows_img)[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90])

    # figure: aggregation (the same drawing as report.py)
    from report import plot_aggregation
    plot_aggregation(res, out / "aggregation.png")
    print(json.dumps({"video_auc": res["metrics"]["video_auc_mean"], "pointing_game": pg}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
