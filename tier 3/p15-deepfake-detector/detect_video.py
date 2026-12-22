"""Is this video (or photo) real or a face swap? Frame-level scores, then a video-level verdict.

    python detect_video.py samples/videos/person901_deepfakes.mp4 --model samples/best_model_local.pt -o out
    python detect_video.py samples/videos --model samples/best_model_local.pt -o out          # a whole folder
    python detect_video.py my_clip.mp4 --every 5 --cam -o out                                 # + Grad-CAM picture

For each input: NAME_scored.mp4 (each face boxed and labelled with P(fake)), NAME_frames.csv, NAME_cam.jpg with
--cam (where the model looks, on the most suspicious frame) and one summary line. The verdict is FAKE when the
mean P(fake) over the frames is at least the threshold stored in the model (chosen on the validation videos; change it
with --threshold).

Trained on synthetic faces: the bundled model shows the pipeline working; for real videos train on
FaceForensics++ / Celeb-DF with the notebook first.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

from fakeface.detect import FaceDetector, crop_face
from fakeface.engine import predict
from fakeface.explain import grad_cam, heat_overlay
from fakeface.models import Detector

VID = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
IMG = {".jpg", ".jpeg", ".png", ".bmp"}


def load_model(path):
    ck = torch.load(str(path), map_location="cpu", weights_only=False)
    net = Detector(ck["backbone"], pretrained=False)
    net.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in ck["state_dict"].items()})
    net.eval()
    return net, int(ck.get("size", 128)), float(ck.get("threshold", 0.5))


def frames_of(path: Path, every: int, max_frames: int):
    if path.suffix.lower() in IMG:
        im = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
        yield 0, im[:, :, ::-1].copy()
        return
    cap = cv2.VideoCapture(str(path))
    k = n = 0
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        if k % every == 0:
            yield k, fr[:, :, ::-1].copy()
            n += 1
            if max_frames and n >= max_frames:
                break
        k += 1


def colour(p: float):
    return (220, 60, 61) if p >= 0.5 else (10, 172, 35)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("--model", default="samples/best_model_local.pt")
    ap.add_argument("-o", "--out", default="out")
    ap.add_argument("--every", type=int, default=1, help="score every N-th frame")
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--threshold", type=float, default=None,
                    help="mean P(fake) for a FAKE verdict (default: the one stored in the model, chosen on validation)")
    ap.add_argument("--cam", action="store_true", help="save a Grad-CAM picture of the most suspicious frame")
    a = ap.parse_args(argv)
    net, size, thr_model = load_model(a.model)
    if a.threshold is None:
        a.threshold = thr_model
    det = FaceDetector()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    files = []
    for s in a.inputs:
        p = Path(s)
        files += sorted(q for q in p.iterdir() if q.suffix.lower() in VID | IMG) if p.is_dir() else [p]
    summary = []
    for f in files:
        rows, vis_frames, crops = [], [], []
        for k, fr in frames_of(f, a.every, a.max_frames):
            faces = det.detect(fr)
            vis = fr.copy()
            if faces:
                box = faces[0]
                c = cv2.resize(crop_face(fr, box, 160), (size, size), interpolation=cv2.INTER_AREA)
                p = float(predict(net, c[None])[0])
                crops.append((p, c))
                x0, y0, x1, y1 = box[:4]
                cv2.rectangle(vis, (x0, y0), (x1, y1), colour(p), 2)
                lab = f"fake {p:.2f}"
                cv2.putText(vis, lab, (x0, max(y0 - 6, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
                cv2.putText(vis, lab, (x0, max(y0 - 6, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
            else:
                p = float("nan")
            rows.append({"frame": k, "face_found": int(bool(faces)), "p_fake": round(p, 4) if faces else ""})
            vis_frames.append(vis)
        ps = np.array([r["p_fake"] for r in rows if r["p_fake"] != ""], float)
        if len(ps) == 0:
            print(f"{f.name}: no face found")
            continue
        mean = float(ps.mean())
        verdict = "FAKE" if mean >= a.threshold else "REAL"
        with (out / f"{f.stem}_frames.csv").open("w", newline="") as fh:
            wr = csv.DictWriter(fh, list(rows[0].keys()))
            wr.writeheader()
            wr.writerows(rows)
        if f.suffix.lower() in VID:
            h, w = vis_frames[0].shape[:2]
            vw = cv2.VideoWriter(str(out / f"{f.stem}_scored.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 12, (w, h))
            for v in vis_frames:
                cv2.putText(v, f"{verdict}  mean P(fake) {mean:.2f}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3,
                            cv2.LINE_AA)
                cv2.putText(v, f"{verdict}  mean P(fake) {mean:.2f}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                            colour(1.0 if verdict == "FAKE" else 0.0), 2, cv2.LINE_AA)
                vw.write(v[:, :, ::-1])
            vw.release()
        else:
            cv2.imwrite(str(out / f"{f.stem}_scored.jpg"), vis_frames[0][:, :, ::-1])
        if a.cam:
            p, c = max(crops, key=lambda t: t[0])
            cam = grad_cam(net, c)
            pic = np.hstack([cv2.resize(c, (256, 256)), cv2.resize(heat_overlay(c, cam), (256, 256))])
            cv2.imwrite(str(out / f"{f.stem}_cam.jpg"), pic[:, :, ::-1])
        line = (f"{f.name}: {verdict} (mean P(fake) {mean:.2f}, threshold {a.threshold:.2f}, "
                f"{int((ps >= 0.5).sum())}/{len(ps)} frames above 0.5, "
                f"faces found in {sum(r['face_found'] for r in rows)}/{len(rows)} frames)")
        print(line)
        summary.append(line)
    (out / "summary.txt").write_text("\n".join(summary) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
