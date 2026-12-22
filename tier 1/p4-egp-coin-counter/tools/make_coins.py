#!/usr/bin/env python3
"""Render overhead phone photos of scattered Egyptian coins + a reference card.

Coins are drawn to scale (21 / 23 / 25 mm) with metallic shading, a raised rim,
relief detail, reeded edges and contact shadows: silver 25 PT, gold 50 PT,
bimetallic 1 EGP and optionally the old all-gold 25 mm 50 PT. A white ID-1
sized card (85.6 x 54 mm) lies somewhere in the frame as the scale reference.
The flat scene is then viewed by a slightly tilted phone (random homography),
with uneven light, blur, noise and JPEG compression.

  python tools/make_coins.py --n 30 --out data/coins
  python tools/make_coins.py --n 30 --legacy 0.3 --out data/coins_legacy

Writes photos/*.jpg and gt/*.json (true centres in photo pixels, denominations, total).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from coins.denominations import CURRENT, ID1_MM, LEGACY  # noqa: E402

PPM = 8.0                     # rendering resolution of the flat scene, px per mm
TABLE_MM = (300.0, 225.0)     # scene size


def metal(colour, rng):
    """Base BGR colour of a fresh-ish coin metal, with some wear variation."""
    if colour == "silver":
        base = np.array([188, 186, 180], float)
    else:  # brass
        base = np.array([70, 160, 205], float)
    return base * rng.uniform(0.85, 1.08)


def draw_coin(canvas, shadow, c, r, coin, rng):
    """Draw one coin (radius r px) centred at c on the float canvas."""
    x0, y0 = int(c[0] - r - 6), int(c[1] - r - 6)
    size = int(2 * r + 12)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    dx, dy = xx - (c[0] - x0), yy - (c[1] - y0)
    rho = np.sqrt(dx ** 2 + dy ** 2) / r
    inside = rho <= 1.0
    ang = rng.uniform(0, 2 * np.pi)  # light direction
    shade = 0.82 + 0.22 * ((dx * np.cos(ang) + dy * np.sin(ang)) / r)  # dome-like shading
    relief = cv2.GaussianBlur(rng.normal(0, 1, (size, size)).astype(np.float32), (0, 0), 1.6) * 0.10
    # relief rings + a fake portrait/numeral blob
    relief += 0.08 * np.cos(rho * 40) * (rho > 0.78)
    blob = np.exp(-(((dx - rng.uniform(-0.2, 0.2) * r) / (0.35 * r)) ** 2 + ((dy) / (0.45 * r)) ** 2))
    relief += 0.10 * blob * np.sin(dx / 3.0 + dy / 5.0)
    rim = (rho > 0.88) & (rho <= 1.0)
    if coin.colour == "bimetal":
        col_c, col_r = metal("gold", rng), metal("silver", rng)
        centre = rho <= 0.62
        base = np.where(centre[..., None], col_c, col_r)
    else:
        base = np.broadcast_to(metal(coin.colour, rng), (size, size, 3))
    val = base * (shade + relief)[..., None]
    val = np.where(rim[..., None], val * 1.08, val)
    val = np.where(((rho > 0.97) & (rho <= 1.0))[..., None], val * 0.55, val)  # reeded edge darkens
    alpha = np.clip((1.0 - rho) * r, 0, 1)[..., None]  # 1-px anti-aliased edge
    sub = canvas[y0:y0 + size, x0:x0 + size]
    canvas[y0:y0 + size, x0:x0 + size] = sub * (1 - alpha) + val * alpha
    # contact shadow (drawn into a separate layer, blurred later)
    cv2.circle(shadow, (int(c[0] + 0.07 * r), int(c[1] + 0.09 * r)), int(r * 1.02), 1.0, -1, cv2.LINE_AA)
    return inside


def background(rng, h, w):
    kind = rng.choice(["wood", "cloth", "dark", "paper"])
    small = rng.normal(0, 1, (h // 6, w // 6)).astype(np.float32)
    if kind == "wood":
        x = np.linspace(0, 1, w // 6, dtype=np.float32)[None, :]
        y = np.linspace(0, 1, h // 6, dtype=np.float32)[:, None]
        g = np.sin(70 * (y + 0.03 * np.sin(6 * x)) + 2 * cv2.GaussianBlur(small, (0, 0), 6))
        tex = np.array([55, 95, 140], np.float32)[None, None] * (0.85 + 0.12 * g[..., None])
    else:
        base = {"cloth": [120, 60, 40], "dark": [40, 38, 36], "paper": [200, 205, 210]}[str(kind)]
        tex = np.array(base, np.float32) * rng.uniform(0.9, 1.1, 3).astype(np.float32)
        tex = tex[None, None] * (1 + 0.06 * cv2.GaussianBlur(small, (0, 0), 1.0)[..., None])
    return cv2.resize(tex, (w, h)), str(kind)


def render(rng, n_coins, legacy_frac, photo=(1600, 1200), only=None, tilt=0.04):
    W, H = int(TABLE_MM[0] * PPM), int(TABLE_MM[1] * PPM)
    canvas, bg_kind = background(rng, H, W)
    bare = canvas.copy()  # background only: used to fill the photo beyond the scene
    shadow = np.zeros((H, W), np.float32)
    # reference card: white, slight print, rounded corners, placed near an edge
    cw, ch = ID1_MM[0] * PPM, ID1_MM[1] * PPM
    f = 0.05 + 1.1 * tilt  # keep everything away from the scene border (it may fall outside the photo)
    ix, iy = f * W, f * H
    card_c = np.array([rng.uniform(cw / 2 + ix, W - cw / 2 - ix),
                       rng.choice([ch / 2 + iy + 20, H - ch / 2 - iy - 20])])
    card_a = rng.uniform(-25, 25)
    rect = ((float(card_c[0]), float(card_c[1])), (float(cw), float(ch)), float(card_a))
    card_pts = cv2.boxPoints(rect).astype(np.float32)
    card_mask = np.zeros((H, W), np.uint8)
    cv2.fillPoly(card_mask, [card_pts.astype(np.int32)], 255, cv2.LINE_AA)
    card_mask = cv2.morphologyEx(card_mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25)))
    cv2.fillPoly(shadow, [(card_pts + [4, 5]).astype(np.int32)], 0.8)
    m = (card_mask > 0)[..., None]
    canvas = np.where(m, np.array([238, 240, 242], np.float32), canvas)
    # card print: a stripe and text-like bars so it is not a blank patch
    R = cv2.getRotationMatrix2D((float(card_c[0]), float(card_c[1])), -card_a, 1.0)
    for k in range(5):
        p = np.array([[card_c[0] - cw * 0.4, card_c[1] - ch * 0.25 + k * ch * 0.12],
                      [card_c[0] - cw * 0.4 + rng.uniform(0.2, 0.5) * cw, card_c[1] - ch * 0.25 + k * ch * 0.12]])
        p = (np.c_[p, np.ones(2)] @ R.T).astype(int)
        cv2.line(canvas, tuple(p[0]), tuple(p[1]), (90, 90, 90), 5)
    occupied = [(card_c, np.hypot(cw, ch) / 2 + 10)]

    kinds = CURRENT + (LEGACY if legacy_frac > 0 else [])
    probs = np.array([1.0] * len(CURRENT) + ([legacy_frac * len(CURRENT)] if legacy_frac > 0 else []))
    if only:
        kinds = [c for c in CURRENT + LEGACY if c.key == only]
        probs = np.ones(1)
    coins = []
    tries = 0
    while len(coins) < n_coins and tries < 5000:
        tries += 1
        coin = kinds[rng.choice(len(kinds), p=probs / probs.sum())]
        r = coin.diameter_mm / 2 * PPM
        c = rng.uniform([r + ix, r + iy], [W - r - ix, H - r - iy])
        touching = rng.random() < 0.2  # some coins touch their neighbour
        if any(np.linalg.norm(c - oc) < (rr + r + (0 if touching else 6)) for oc, rr in occupied):
            continue
        occupied.append((c, r))
        coins.append((coin, c, r))
    for coin, c, r in coins:
        draw_coin(canvas, shadow, c, r, coin, rng)
    shadow = cv2.GaussianBlur(shadow, (0, 0), 6)
    coin_mask = np.zeros((H, W), np.float32)
    for coin, c, r in coins:
        cv2.circle(coin_mask, (int(c[0]), int(c[1])), int(r), 1.0, -1, cv2.LINE_AA)
    shadow *= (1 - coin_mask)
    canvas *= (1 - 0.45 * shadow)[..., None]

    # phone view: mild random tilt -> homography from flat scene to photo
    pw, ph = photo
    src = np.float32([[0, 0], [W, 0], [W, H], [0, H]])
    margin = rng.uniform(-tilt, tilt, (4, 2)) * [pw, ph]
    if tilt > 0.05:  # a clearly tilted phone: one side of the table farther away than the other
        side = rng.integers(4)
        k = [(0, 1), (1, 2), (2, 3), (3, 0)][side]
        centre = np.array([pw / 2, ph / 2])
        for j in k:
            margin[j] = (centre - np.array([[0, 0], [pw, 0], [pw, ph], [0, ph]])[j]) * tilt * 1.5 * [[1, 1], [-1, 1], [-1, -1], [1, -1]][j]
    dst = np.float32([[0, 0], [pw, 0], [pw, ph], [0, ph]]) + margin * [[1, 1], [-1, 1], [-1, -1], [1, -1]]
    Hm = cv2.getPerspectiveTransform(src, dst.astype(np.float32))
    img = cv2.warpPerspective(np.clip(canvas, 0, 255).astype(np.uint8), Hm, (pw, ph), flags=cv2.INTER_AREA,
                              borderMode=cv2.BORDER_CONSTANT)
    fill = cv2.warpPerspective(np.clip(bare, 0, 255).astype(np.uint8), Hm, (pw, ph), flags=cv2.INTER_AREA,
                               borderMode=cv2.BORDER_REFLECT)
    inside = cv2.warpPerspective(np.full((H, W), 255, np.uint8), Hm, (pw, ph), flags=cv2.INTER_NEAREST)
    img = np.where(inside[..., None] > 0, img, fill)
    yy, xx = np.mgrid[0:ph // 8, 0:pw // 8].astype(np.float32)
    a = rng.uniform(0, 2 * np.pi)
    g = np.cos(a) * xx / (pw / 8) + np.sin(a) * yy / (ph / 8)
    light = cv2.resize(0.75 + 0.35 * (g - g.min()) / (np.ptp(g) + 1e-6), (pw, ph))
    img = np.clip(img.astype(np.float32) * light[..., None] * rng.uniform(0.92, 1.08, 3), 0, 255)
    img = cv2.GaussianBlur(img, (0, 0), rng.uniform(0.6, 1.2))
    img = np.clip(img + rng.normal(0, 3, img.shape), 0, 255).astype(np.uint8)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(80, 93))])
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)

    def to_photo(p):
        q = np.c_[np.asarray(p, float).reshape(-1, 2), np.ones(len(np.asarray(p).reshape(-1, 2)))] @ Hm.T
        return q[:, :2] / q[:, 2:]

    gt = {"background": bg_kind,
          "card_corners": to_photo(card_pts).round(2).tolist(),
          "coins": [{"key": c.key, "value_egp": c.value_egp, "diameter_mm": c.diameter_mm,
                     "centre": to_photo(p)[0].round(2).tolist(),
                     "radius_px_approx": float(r * np.sqrt(abs(np.linalg.det(Hm[:2, :2])))) / 1.0}
                    for c, p, r in coins]}
    gt["total_egp"] = round(sum(c["value_egp"] for c in gt["coins"]), 2)
    return img, gt


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=30, help="number of photos")
    ap.add_argument("--coins", default="6,18", help="min,max coins per photo")
    ap.add_argument("--legacy", type=float, default=0.0, help="relative frequency of the old 25 mm 50 PT coin")
    ap.add_argument("--seed", type=int, default=4)
    ap.add_argument("--only", help="render a single denomination (e.g. 1egp) - a calibration photo")
    ap.add_argument("--tilt", type=float, default=0.04, help="perspective strength (0 = perfectly overhead)")
    ap.add_argument("--scale", type=float, default=1.0,
                    help="resize the 1600x1200 photos (0.5 = 800x600, 2.5 = 12 MP) to test other resolutions")
    ap.add_argument("--out", type=Path, default=Path("data/coins"))
    a = ap.parse_args(argv)
    rng = np.random.default_rng(a.seed)
    lo, hi = (int(v) for v in a.coins.split(","))
    (a.out / "photos").mkdir(parents=True, exist_ok=True)
    (a.out / "gt").mkdir(parents=True, exist_ok=True)
    for i in range(a.n):
        img, gt = render(rng, int(rng.integers(lo, hi + 1)), a.legacy, only=a.only, tilt=a.tilt)
        if a.scale != 1.0:
            img = cv2.resize(img, None, fx=a.scale, fy=a.scale,
                             interpolation=cv2.INTER_AREA if a.scale < 1 else cv2.INTER_CUBIC)
            gt["card_corners"] = (np.array(gt["card_corners"]) * a.scale).round(2).tolist()
            for c in gt["coins"]:
                c["centre"] = (np.array(c["centre"]) * a.scale).round(2).tolist()
                c["radius_px_approx"] *= a.scale
        cv2.imwrite(str(a.out / "photos" / f"coins_{i:03d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        (a.out / "gt" / f"coins_{i:03d}.json").write_text(json.dumps(gt))
    print(f"wrote {a.n} photos to {a.out}/photos")


if __name__ == "__main__":
    main()
