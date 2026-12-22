"""Face detection and cropping: the first stage of the pipeline.

YuNet (Wu et al., a small CNN face detector shipped with OpenCV's model zoo, MIT licence) is bundled in
fakeface/models/. If it cannot run, OpenCV's classic Haar cascade (Viola-Jones) is the fallback.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

MODELS = Path(__file__).resolve().parent / "models"
YUNET = MODELS / "face_detection_yunet_2023mar.onnx"
HAAR = MODELS / "haarcascade_frontalface_default.xml"


class FaceDetector:
    def __init__(self, method: str = "yunet", score: float = 0.6):
        self.method = method
        self.score = score
        self._yn = None
        self._haar = None
        if method == "yunet":
            try:
                self._yn = cv2.FaceDetectorYN.create(str(YUNET), "", (320, 320), score, 0.3, 50)
            except Exception:       # noqa: BLE001 - very old OpenCV builds
                self.method = "haar"
        if self.method == "haar":
            self._haar = cv2.CascadeClassifier(str(HAAR))

    def detect(self, rgb: np.ndarray) -> list[tuple[int, int, int, int, float]]:
        """Faces as (x0, y0, x1, y1, score), largest first."""
        h, w = rgb.shape[:2]
        out = []
        if self._yn is not None:
            self._yn.setInputSize((w, h))
            _, faces = self._yn.detect(np.ascontiguousarray(rgb[:, :, ::-1]))
            if faces is not None:
                for f in faces:
                    x, y, fw, fh = f[:4]
                    out.append((int(x), int(y), int(x + fw), int(y + fh), float(f[-1])))
        else:
            g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
            for (x, y, fw, fh) in self._haar.detectMultiScale(g, 1.1, 4, minSize=(40, 40)):
                out.append((int(x), int(y), int(x + fw), int(y + fh), 1.0))
        out.sort(key=lambda b: -(b[2] - b[0]) * (b[3] - b[1]))
        return out


def crop_face(rgb: np.ndarray, box, size: int = 160, margin: float = 1.3) -> np.ndarray:
    """Square crop around the box, enlarged by `margin` (so the blending boundary and some background are in),
    padded at the image border, resized to size x size."""
    x0, y0, x1, y1 = box[:4]
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    half = max(x1 - x0, y1 - y0) * margin / 2
    X0, Y0, X1, Y1 = int(round(cx - half)), int(round(cy - half)), int(round(cx + half)), int(round(cy + half))
    h, w = rgb.shape[:2]
    pad = max(0, -X0, -Y0, X1 - w, Y1 - h)
    src = cv2.copyMakeBorder(rgb, pad, pad, pad, pad, cv2.BORDER_REFLECT) if pad else rgb
    crop = src[Y0 + pad:Y1 + pad, X0 + pad:X1 + pad]
    return cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA if crop.shape[0] > size else cv2.INTER_LINEAR)


def crop_region(box, margin: float = 1.3) -> tuple[int, int, int, int]:
    x0, y0, x1, y1 = box[:4]
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    half = max(x1 - x0, y1 - y0) * margin / 2
    return int(round(cx - half)), int(round(cy - half)), int(round(cx + half)), int(round(cy + half))
