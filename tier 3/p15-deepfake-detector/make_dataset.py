"""Render the synthetic face dataset and the demo clips.

    python make_dataset.py --out data/synth                  # 160 identities x 5 videos x 10 frames, ~10 min
    python make_dataset.py --out data/synth --small          # 16 identities, ~1 min (tests, a quick look)
    python make_dataset.py --demo-videos samples/videos      # the 10 demo clips only
"""
from __future__ import annotations

import argparse
import collections
import time

from fakeface.data import demo_videos, make_dataset, read_manifest


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data/synth")
    ap.add_argument("--small", action="store_true")
    ap.add_argument("--ids", nargs=3, type=int, metavar=("TRAIN", "VAL", "TEST"))
    ap.add_argument("--frames", type=int, default=10)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--demo-videos", help="write the demo clips to this folder and stop")
    a = ap.parse_args(argv)
    if a.demo_videos:
        ps = demo_videos(a.demo_videos)
        print(f"{len(ps)} demo clips in {a.demo_videos}")
        return 0
    ids = a.ids or ((10, 3, 3) if a.small else (112, 24, 24))
    t = time.time()
    path = make_dataset(a.out, ids, a.frames, workers=a.workers)
    rows = read_manifest(path)
    c = collections.Counter((r["split"], r["method"]) for r in rows)
    det = sum(r["detected"] for r in rows) / len(rows)
    print(f"{len(rows)} face crops in {time.time() - t:.0f} s; face detector found {det:.1%} of faces")
    for sp in ("train", "val", "test", "test_lq"):
        print(f"  {sp:8s} " + ", ".join(f"{m} {c[(sp, m)]}" for m in ("real", "deepfakes", "faceswap", "face2face",
                                                                        "neuraltextures")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
