#!/usr/bin/env python3
"""Figures for the report: pipeline stages, and the diameter/colour feature space.

  python tools/pipeline_figure.py photo.jpg -o docs/pipeline.jpg
  python tools/pipeline_figure.py --scatter data/heldout -o docs/feature_space.png
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from coins.counter import count_coins  # noqa: E402
from coins.denominations import load_spec  # noqa: E402
from count_coins import annotate  # noqa: E402


def panel(img, title, h=420):
    img = cv2.resize(img, (int(img.shape[1] * h / img.shape[0]), h), interpolation=cv2.INTER_AREA)
    bar = np.full((40, img.shape[1], 3), 255, np.uint8)
    cv2.putText(bar, title, (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (30, 30, 30), 2, cv2.LINE_AA)
    return cv2.copyMakeBorder(np.vstack([bar, img]), 0, 0, 0, 10, cv2.BORDER_CONSTANT, value=(255, 255, 255))


def stages(photo, out):
    img = cv2.imread(str(photo))
    res = count_coins(img, load_spec(legacy=True))
    a = img.copy()
    cv2.polylines(a, [res.card.astype(np.int32)], True, (255, 0, 255), 4, cv2.LINE_AA)
    top = res.topdown.copy()
    for d in res.coins:
        c = cv2.perspectiveTransform(np.float64([[d.centre]]), res.H)[0, 0]
        r = d.diameter_mm * res.px_per_mm / 2
        cv2.circle(top, (int(c[0]), int(c[1])), int(r), (0, 255, 0), 2, cv2.LINE_AA)
        cv2.circle(top, (int(c[0]), int(c[1])), int(0.42 * r), (255, 0, 0), 1, cv2.LINE_AA)
        cv2.circle(top, (int(c[0]), int(c[1])), int(0.8 * r), (0, 0, 255), 1, cv2.LINE_AA)
    pans = [panel(img, "1. photo"), panel(a, "2. reference card (85.6 x 54 mm)"),
            panel(res.topdown, "3. top-down + white balance"),
            panel(top, "4. circles, edge fit, colour zones"), panel(annotate(img, res), "5. denominations + total")]
    row1 = np.hstack(pans[:3])
    row2 = np.hstack(pans[3:])
    w = max(row1.shape[1], row2.shape[1])
    pad = lambda r: cv2.copyMakeBorder(r, 0, 10, 0, w - r.shape[1], cv2.BORDER_CONSTANT, value=(255, 255, 255))
    cv2.imwrite(str(out), np.vstack([pad(row1), pad(row2)]), [cv2.IMWRITE_JPEG_QUALITY, 85])


def scatter(folder, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    spec = load_spec(legacy=True)
    pts = {}
    for f in sorted((folder / "photos").glob("*.jpg")):
        gt = json.loads((folder / "gt" / f"{f.stem}.json").read_text())
        res = count_coins(cv2.imread(str(f)), spec)
        for g in gt["coins"]:
            d = [np.linalg.norm(c.centre - np.array(g["centre"])) for c in res.coins]
            if d and min(d) < 0.5 * g["radius_px_approx"]:
                c = res.coins[int(np.argmin(d))]
                pts.setdefault(g["key"], []).append((c.diameter_mm, c.b_centre - c.b_ring, c.b_centre))
    names = {c.key: c.label for c in spec}
    cols = {"25pt": "#7f7f7f", "50pt": "#e69f00", "1egp": "#009e73", "50pt_old": "#0072b2"}
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    for k, v in pts.items():
        v = np.array(v)
        ax[0].scatter(v[:, 0], v[:, 2], s=10, alpha=0.6, c=cols[k], label=names[k])
        ax[1].scatter(v[:, 0], v[:, 1], s=10, alpha=0.6, c=cols[k], label=names[k])
    for c in spec:
        for a_ in ax:
            a_.axvline(c.diameter_mm, color="k", lw=0.5, ls=":")
    ax[0].set(xlabel="measured diameter (mm)", ylabel="centre yellowness b*", title="Size alone: 25 mm is ambiguous")
    ax[1].set(xlabel="measured diameter (mm)", ylabel="centre b*  -  ring b*", title="Bimetal test separates 1 EGP from old 50 PT")
    ax[0].legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(out, dpi=130)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("photo", nargs="?", type=Path)
    ap.add_argument("--scatter", type=Path)
    ap.add_argument("-o", "--out", type=Path, required=True)
    a = ap.parse_args(argv)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    if a.scatter:
        scatter(a.scatter, a.out)
    else:
        stages(a.photo, a.out)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
