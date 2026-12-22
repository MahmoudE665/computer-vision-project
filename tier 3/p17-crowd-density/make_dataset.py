"""Render the synthetic crowd dataset (and the gate-queue video for the rate-of-increase demo).

    python make_dataset.py --out data/synth                       # 400 / 80 / 120 / 80 images, ~10 min
    python make_dataset.py --out data/synth --small               # 60 / 20 / 20 / 20, ~1 min (tests, a quick try)
    python make_dataset.py --video-only --video-out samples/video  # just the video
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

from crowdsafe.data import make_split


def write_video(out_dir: Path, seconds: float = 90.0, fps: float = 2.0, playback_fps: float = 8.0, seed: int = 17):
    from crowdsafe.synth import render_video
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    frames, heads, grounds, cam, y_max = render_video(rng, seconds=seconds, fps=fps)
    h, w = frames[0].shape[:2]
    vw = cv2.VideoWriter(str(out_dir / "gate_queue.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), playback_fps, (w, h))
    for f in frames:
        vw.write(f[:, :, ::-1])
    vw.release()
    offsets = np.cumsum([0] + [len(x) for x in heads])
    goffsets = np.cumsum([0] + [len(x) for x in grounds])
    np.savez_compressed(out_dir / "gate_queue_truth.npz", heads=np.concatenate(heads), offsets=offsets,
                        ground=np.concatenate(grounds), ground_offsets=goffsets,
                        seconds_per_frame=np.float32(1.0 / fps))
    cam.save(out_dir / "camera.json")
    (out_dir / "video_info.json").write_text(json.dumps({"frames": len(frames), "capture_fps": fps,
                                                       "playback_fps": playback_fps, "y_max": y_max,
                                                       "people_last_frame": int(len(grounds[-1]))}, indent=1))
    print(f"video: {len(frames)} frames ({seconds:.0f} s at {fps} fps), up to {max(len(g) for g in grounds)} people "
          f"-> {out_dir / 'gate_queue.mp4'}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data/synth")
    ap.add_argument("--small", action="store_true")
    ap.add_argument("--counts", nargs=4, type=int, metavar=("TRAIN", "VAL", "TEST", "SHIFT"))
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--video-only", action="store_true")
    ap.add_argument("--video-out", default=None, help="also render the gate-queue video into this folder")
    a = ap.parse_args(argv)
    if not a.video_only:
        counts = a.counts or ((60, 20, 20, 20) if a.small else (400, 80, 120, 80))
        for split, n in zip(("train", "val", "test", "shift"), counts):
            t = time.time()
            p = make_split(a.out, split, n, workers=a.workers)
            s = json.loads((p / "summary.json").read_text())
            print(f"{split:6s} {n:4d} images, {s['count_min']}-{s['count_max']} heads (mean {s['count_mean']:.0f}), "
                  f"{time.time() - t:.0f} s")
    if a.video_only or a.video_out:
        write_video(Path(a.video_out or "samples/video"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
