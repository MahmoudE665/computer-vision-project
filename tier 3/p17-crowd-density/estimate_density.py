"""Estimate crowd density in photos or a video, colour the plaza by safety level, and watch the rate of increase.

    python estimate_density.py samples/images --model samples/best_model_local.pt -o out
    python estimate_density.py samples/video/gate_queue.mp4 --camera samples/video/camera.json \\
        --model samples/best_model_local.pt --capture-fps 2 --truth samples/video/gate_queue_truth.npz -o out

Without --camera (or a camera json next to an image), the output is a count and a density heat map: turning
people per pixel into people per square metre needs the camera's height, tilt and field of view
(tools/make_camera.py writes that file from three measurements).

Outputs: NAME_density.jpg per image; for a video NAME_monitor.mp4, NAME_timeline.csv, NAME_timeline.png and,
with --truth, the same curves for the ground truth.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

from crowdsafe.camera import Camera
from crowdsafe.engine import predict_maps_images
from crowdsafe.models import DensityNet
from crowdsafe.safety import LEVEL_NAMES, Monitor, ZoneGrid, level_of, overlay

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}
VID_EXT = {".mp4", ".avi", ".mov", ".mkv"}


def load_model(path: str | Path):
    ck = torch.load(str(path), map_location="cpu", weights_only=False)
    net = DensityNet(ck["backbone"], pretrained=False, width=ck.get("width", 32))
    net.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in ck["state_dict"].items()})
    net.eval()
    return net, float(ck.get("target_scale", 100.0))


def heat_only(img: np.ndarray, d8: np.ndarray, title: str) -> np.ndarray:
    h, w = img.shape[:2]
    m = cv2.resize(d8, (w, h), interpolation=cv2.INTER_LINEAR)
    m = cv2.GaussianBlur(m, (0, 0), 4)
    v = np.clip(m / max(float(np.percentile(m, 99.5)), 1e-6), 0, 1)
    cm = cv2.applyColorMap((v * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)[:, :, ::-1]
    a = np.clip(v * 1.2, 0, 0.6)[..., None]
    out = (img * (1 - a) + cm * a).astype(np.uint8)
    for i, t in enumerate([title, f"people in view: {d8.sum():.0f}",
                           "no camera calibration: no people/m2 or safety level"]):
        cv2.putText(out, t, (8, 22 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(out, t, (8, 22 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def camera_for(path: Path, given: str | None, shape) -> Camera | None:
    cand = [Path(given)] if given else [path.with_suffix(".json"), path.parent / "camera.json"]
    for c in cand:
        if c.exists():
            try:
                cam = Camera.load(c)
            except (TypeError, KeyError, json.JSONDecodeError):
                continue
            if (cam.height, cam.width) != tuple(shape[:2]):
                sx, sy = shape[1] / cam.width, shape[0] / cam.height
                cam = Camera(shape[1], shape[0], cam.f * sx, cam.height_m, cam.pitch_deg, cam.cx * sx, cam.cy * sy)
            return cam
    return None


def read_rgb(p: Path) -> np.ndarray:
    im = cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)
    if im is None:
        raise ValueError(f"cannot read {p}")
    h, w = im.shape[:2]
    im = im[: h // 16 * 16, : w // 16 * 16]
    return im[:, :, ::-1].copy()


def write_rgb(p: Path, rgb: np.ndarray) -> None:
    ok, buf = cv2.imencode(p.suffix, rgb[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90])
    buf.tofile(str(p))


def process_images(paths, net, scale, args, out: Path) -> None:
    for p in paths:
        img = read_rgb(p)
        d8 = predict_maps_images(net, [img], scale)[0]
        cam = camera_for(p, args.camera, img.shape)
        if cam is None:
            vis = heat_only(img, d8, p.name)
            line = f"{p.name}: {d8.sum():.0f} people (no camera calibration)"
        else:
            g = ZoneGrid(cam, zone_m=args.zone)
            _, rho = g.zone_density(d8)
            peak = float(rho[g.usable].max()) if g.usable.any() else 0.0
            vis = overlay(img, g, d8, tuple(args.levels), title=p.name)
            line = f"{p.name}: {d8.sum():.0f} people, densest {args.zone:g} m zone {peak:.1f} people/m2 -> " \
                   f"{LEVEL_NAMES[level_of(peak, tuple(args.levels))]}"
        write_rgb(out / f"{p.stem}_density.jpg", vis)
        print(line)


def truth_maps(path: str, shape, n_frames: int):
    t = np.load(path)
    off = t["offsets"]
    h8, w8 = shape[0] // 8, shape[1] // 8
    maps = []
    for k in range(min(n_frames, len(off) - 1)):
        hd = t["heads"][off[k]:off[k + 1]]
        m = np.zeros((h8, w8), np.float32)
        if len(hd):
            np.add.at(m, (np.clip((hd[:, 1] // 8).astype(int), 0, h8 - 1), np.clip((hd[:, 0] // 8).astype(int), 0, w8 - 1)), 1)
        maps.append(m)
    return maps


def process_video(path: Path, net, scale, args, out: Path) -> None:
    cap = cv2.VideoCapture(str(path))
    fps_file = cap.get(cv2.CAP_PROP_FPS) or 8.0
    cap_fps = args.capture_fps or fps_file
    frames = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        h, w = fr.shape[:2]
        frames.append(fr[: h // 16 * 16, : w // 16 * 16, ::-1].copy())
        if args.max_frames and len(frames) >= args.max_frames:
            break
    if not frames:
        raise SystemExit(f"cannot read frames from {path}")
    cam = camera_for(path, args.camera, frames[0].shape)
    if cam is None:
        raise SystemExit("a video needs --camera (people per m2 and the rate alarm need the calibration)")
    grid = ZoneGrid(cam, zone_m=args.zone)
    kw = dict(thresholds=tuple(args.levels), rate_alarm=args.rate_alarm, horizon=args.horizon,
              min_density=args.min_density)
    mon, mon_t = Monitor(**kw), Monitor(**kw)
    gt = truth_maps(args.truth, frames[0].shape, len(frames)) if args.truth else None
    vw = cv2.VideoWriter(str(out / f"{path.stem}_monitor.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps_file,
                         (frames[0].shape[1], frames[0].shape[0]))
    rows = []
    for k, img in enumerate(frames):
        t = k / cap_fps
        d8 = predict_maps_images(net, [img], scale)[0]
        _, rho = grid.zone_density(d8)
        st = mon.update(t, rho, grid.usable)
        row = {"t_s": round(t, 2), "count": round(float(d8.sum()), 1), "peak_density": round(st["peak"], 3),
               "max_rate_per_min": round(st["max_rate"], 3), "level": LEVEL_NAMES[st["level"]],
               "alerts": " | ".join(st["alerts"])}
        if gt is not None and k < len(gt):
            _, rho_t = grid.zone_density(gt[k])
            s2 = mon_t.update(t, rho_t, grid.usable)
            row.update({"true_count": round(float(gt[k].sum()), 1), "true_peak_density": round(s2["peak"], 3),
                        "true_level": LEVEL_NAMES[s2["level"]], "true_alerts": " | ".join(s2["alerts"])})
        rows.append(row)
        vis = overlay(img, grid, d8, tuple(args.levels), title=f"{path.stem}  t = {t:.1f} s", alerts=st["alerts"])
        vw.write(vis[:, :, ::-1])
    vw.release()
    with (out / f"{path.stem}_timeline.csv").open("w", newline="") as f:
        wr = csv.DictWriter(f, list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)
    timeline_plot(rows, tuple(args.levels), out / f"{path.stem}_timeline.png")
    first = lambda key, pred: next((r["t_s"] for r in rows if pred(r.get(key, ""))), None)  # noqa: E731
    over = first("level", lambda v: v == "OVERCROWDED")
    warn = first("alerts", lambda v: "EARLY WARNING" in v or "RISING" in v)
    print(f"{path.name}: {len(frames)} frames; first alarm at {warn} s, first OVERCROWDED zone at {over} s")
    if gt is not None:
        tover = first("true_level", lambda v: v == "OVERCROWDED")
        print(f"  ground truth: first OVERCROWDED zone at {tover} s; count MAE over the clip "
              f"{np.mean([abs(r['count'] - r['true_count']) for r in rows]):.1f}")


def timeline_plot(rows, levels, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t = [r["t_s"] for r in rows]
    fig, ax = plt.subplots(figsize=(8, 3.6), dpi=130)
    ax.axhspan(0, levels[0], color="#0aac23", alpha=0.08)
    ax.axhspan(levels[0], levels[1], color="#fbb315", alpha=0.12)
    ax.axhspan(levels[1], max(levels[1] * 1.8, max(r["peak_density"] for r in rows) * 1.1), color="#dc3c3d", alpha=0.08)
    ax.plot(t, [r["peak_density"] for r in rows], color="#257de0", lw=2, label="estimated")
    if "true_peak_density" in rows[0]:
        ax.plot(t, [r["true_peak_density"] for r in rows], color="#f47230", lw=2, label="ground truth")
    al = [r["t_s"] for r in rows if r["alerts"]]
    if al:
        ax.axvline(al[0], color="#191919", lw=1, ls="--")
        ax.text(al[0], ax.get_ylim()[1] * 0.95, " first alarm", fontsize=8, va="top", color="#191919")
    ax.set_xlabel("time (s)", color="#666666")
    ax.set_ylabel("densest zone (people/m2)", color="#666666")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+", help="images, folders of images, or a video")
    ap.add_argument("--model", default="samples/best_model_local.pt")
    ap.add_argument("--camera", help="camera.json (height, tilt, focal length)")
    ap.add_argument("-o", "--out", default="out")
    ap.add_argument("--zone", type=float, default=3.0, help="zone size in metres")
    ap.add_argument("--levels", nargs=2, type=float, default=[2.0, 4.0], metavar=("CAUTION", "OVERCROWDED"),
                    help="people/m2 where CAUTION and OVERCROWDED start")
    ap.add_argument("--rate-alarm", type=float, default=0.6, help="people/m2 per minute")
    ap.add_argument("--horizon", type=float, default=90.0, help="early warning: seconds ahead")
    ap.add_argument("--min-density", type=float, default=1.0,
                    help="rate alarms only for zones with at least this many people/m2")
    ap.add_argument("--capture-fps", type=float, default=0.0, help="frames per second of real time in the video")
    ap.add_argument("--truth", help="ground-truth .npz of a synthetic video")
    ap.add_argument("--max-frames", type=int, default=0)
    a = ap.parse_args(argv)
    torch.set_num_threads(max(torch.get_num_threads(), 1))
    net, scale = load_model(a.model)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    imgs, vids = [], []
    for s in a.inputs:
        p = Path(s)
        if p.is_dir():
            imgs += sorted(q for q in p.iterdir() if q.suffix.lower() in IMG_EXT)
        elif p.suffix.lower() in VID_EXT:
            vids.append(p)
        elif p.suffix.lower() in IMG_EXT:
            imgs.append(p)
        else:
            print(f"skipping {p}")
    if imgs:
        process_images(imgs, net, scale, a, out)
    for v in vids:
        process_video(v, net, scale, a, out)
    print(f"results in {out}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
