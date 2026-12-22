"""Real datasets -> the same face-crop manifest as the synthetic data (so every experiment runs unchanged).

FaceForensics++ (request access at github.com/ondyari/FaceForensics, then its download script, c23 videos):
    python tools/prepare_videos.py --ffpp /content/ffpp --out data/ffpp
        expects original_sequences/youtube/c23/videos/*.mp4 and
                manipulated_sequences/{Deepfakes,FaceSwap,Face2Face,NeuralTextures}/c23/videos/*.mp4
Any two folders (e.g. Celeb-DF v2's Celeb-real + Celeb-synthesis, or your own clips):
    python tools/prepare_videos.py --real data/real_videos --fake data/fake_videos --out data/mine
DFDC sample (Kaggle 'deepfake-detection-challenge', train_sample_videos with metadata.json):
    python tools/prepare_videos.py --dfdc /kaggle/input/deepfake-detection-challenge/train_sample_videos --out data/dfdc

Frames: --frames evenly spaced per video (default 10). Faces: the bundled YuNet detector; frames without a face are
skipped. Splits: by identity for FF++ (the target id in '000_003.mp4' and the original '000.mp4' stay together),
by video otherwise; 70 / 15 / 15 with --seed. 'test_lq' = the test crops re-compressed at JPEG quality 35.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fakeface.data import FIELDS  # noqa: E402
from fakeface.detect import FaceDetector, crop_face  # noqa: E402

FFPP_METHODS = {"Deepfakes": "deepfakes", "FaceSwap": "faceswap", "Face2Face": "face2face",
                "NeuralTextures": "neuraltextures"}
VID = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


def frames_of(path: Path, n: int):
    cap = cv2.VideoCapture(str(path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    idx = np.linspace(0, max(total - 1, 0), n).astype(int) if total else range(n)
    for k, i in enumerate(idx):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, fr = cap.read()
        if ok:
            yield k, fr[:, :, ::-1].copy()


def collect(a) -> list[tuple[Path, int, str, str]]:
    """(video path, label, method, identity) for every video."""
    items = []
    if a.ffpp:
        root = Path(a.ffpp)
        for p in sorted((root / "original_sequences/youtube" / a.quality / "videos").glob("*.mp4")):
            items.append((p, 0, "real", p.stem))
        for folder, m in FFPP_METHODS.items():
            for p in sorted((root / "manipulated_sequences" / folder / a.quality / "videos").glob("*.mp4")):
                items.append((p, 1, m, p.stem.split("_")[0]))
    elif a.dfdc:
        root = Path(a.dfdc)
        meta = json.loads((root / "metadata.json").read_text())
        for name, info in sorted(meta.items()):
            lab = 1 if info.get("label") == "FAKE" else 0
            ident = info.get("original") or name
            items.append((root / name, lab, "fake" if lab else "real", Path(ident).stem))
    else:
        for folder, lab in ((a.real, 0), (a.fake, 1)):
            for p in sorted(Path(folder).rglob("*")):
                if p.suffix.lower() in VID:
                    items.append((p, lab, "fake" if lab else "real", p.stem))
    return items


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ffpp")
    ap.add_argument("--quality", default="c23")
    ap.add_argument("--dfdc")
    ap.add_argument("--real")
    ap.add_argument("--fake")
    ap.add_argument("--out", required=True)
    ap.add_argument("--frames", type=int, default=10)
    ap.add_argument("--size", type=int, default=160)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0, help="at most this many videos (quick test)")
    a = ap.parse_args(argv)
    if not (a.ffpp or a.dfdc or (a.real and a.fake)):
        ap.error("give --ffpp, --dfdc, or both --real and --fake")
    items = collect(a)
    if a.limit:
        rng = np.random.default_rng(a.seed)
        items = [items[i] for i in sorted(rng.choice(len(items), min(a.limit, len(items)), replace=False))]
    ids = sorted({it[3] for it in items})
    rng = np.random.default_rng(a.seed)
    rng.shuffle(ids)
    n = len(ids)
    split_of = {i: ("train" if k < 0.7 * n else "val" if k < 0.85 * n else "test") for k, i in enumerate(ids)}
    out = Path(a.out)
    det = FaceDetector()
    rows = []
    for vi, (path, lab, method, ident) in enumerate(items):
        vid = f"{vi:05d}_{method}"
        sp = split_of[ident]
        found = 0
        for k, fr in frames_of(path, a.frames):
            faces = det.detect(fr)
            if not faces:
                continue
            crop = crop_face(fr, faces[0], a.size)
            for s in [sp] + (["test_lq"] if sp == "test" else []):
                im = crop
                if s == "test_lq":
                    ok, buf = cv2.imencode(".jpg", crop[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 35])
                    im = cv2.imdecode(buf, cv2.IMREAD_COLOR)[:, :, ::-1]
                rel = Path("crops") / s / vid / f"{k:02d}.jpg"
                (out / rel).parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(out / rel), im[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 95])
                rows.append({"path": str(rel), "split": s, "video": vid, "identity": ident, "label": lab,
                             "method": method, "frame": k, "detected": 1, "mask": ""})
            found += 1
        print(f"[{vi + 1}/{len(items)}] {path.name}: {method}, {sp}, faces in {found} frames", flush=True)
    with (out / "manifest.csv").open("w", newline="") as f:
        wr = csv.DictWriter(f, FIELDS)
        wr.writeheader()
        wr.writerows(rows)
    print(f"{len(rows)} crops -> {out / 'manifest.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
