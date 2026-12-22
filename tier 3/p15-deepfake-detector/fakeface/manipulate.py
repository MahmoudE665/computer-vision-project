"""Four face manipulations modelled on the four methods of FaceForensics++ (Rossler et al. 2019), and
self-blended images (Shiohara & Yamasaki 2022) for training without any fakes.

  deepfakes        identity swap by a low-capacity autoencoder: the source face is generated at ~64 px (no skin
                   texture), upsampled, colour-matched imperfectly and blended in with a soft mask that flickers
  faceswap         graphics-based identity swap: sharper (~128 px) but the expression does not follow the target
                   (the mouth stays still while the person talks), stronger colour mismatch, a harder mask edge
  face2face        expression re-enactment: same person, only the mouth region is re-rendered with a different
                   mouth movement, at lower resolution
  neuraltextures   same person, mouth region re-rendered by a 'neural renderer' that leaves the checkerboard
                   pattern of transposed-convolution upsampling

  self_blended     a REAL frame blended with a slightly altered copy of itself (colour, scale, shift, blur) inside
                   a random face-shaped mask: it has the blending boundary and the statistics mismatch of a swap,
                   but needs no fake videos at all
"""
from __future__ import annotations

import cv2
import numpy as np

from .render import Frame, Identity, Pose, background, camera_finish, render_face

METHODS = ("deepfakes", "faceswap", "face2face", "neuraltextures")


def _inner_face_mask(lm: dict, shape, scale_xy=(0.86, 0.92), lower_only: bool = False, jitter=None) -> np.ndarray:
    """Ellipse over the inner face (eyebrows to chin), or only the mouth/jaw region."""
    h, w = shape
    o = lm["outline"]
    c = o.mean(axis=0)
    hw = (o[:, 0].max() - o[:, 0].min()) / 2
    hh = (o[:, 1].max() - o[:, 1].min()) / 2
    le, re = lm.get("left_eye", c), lm.get("right_eye", c)
    ang = float(np.degrees(np.arctan2(re[1] - le[1], re[0] - le[0]))) if "left_eye" in lm and "right_eye" in lm else 0.0
    if jitter is not None:
        c = c + jitter[:2]
        hw *= 1 + jitter[2]
        hh *= 1 + jitter[2]
    m = np.zeros((h, w), np.float32)
    if lower_only:
        mc = (np.asarray(lm.get("mouth_left", c)) + np.asarray(lm.get("mouth_right", c))) / 2
        cv2.ellipse(m, (int(mc[0]), int(mc[1] + 0.05 * hh)), (int(hw * 0.55), int(hh * 0.33)), ang, 0, 360, 1.0, -1)
    else:
        cv2.ellipse(m, (int(c[0]), int(c[1] + 0.08 * hh)), (int(hw * scale_xy[0]), int(hh * scale_xy[1])), ang, 0, 360,
                    1.0, -1)
    return m


def _feather(m: np.ndarray, sigma: float) -> np.ndarray:
    return np.clip(cv2.GaussianBlur(m, (0, 0), max(sigma, 0.3)), 0, 1) if sigma > 0 else m


def _colour_transfer(src: np.ndarray, dst: np.ndarray, mask: np.ndarray, strength: float) -> np.ndarray:
    """Move src's mean and spread (in Lab, inside mask) towards dst's, by `strength` (1 = full match)."""
    sel = mask > 0.5
    if sel.sum() < 20:
        return src
    a = cv2.cvtColor(src, cv2.COLOR_RGB2LAB).astype(np.float32)
    b = cv2.cvtColor(dst, cv2.COLOR_RGB2LAB).astype(np.float32)
    ms, ss = a[sel].mean(0), a[sel].std(0) + 1e-3
    md, sd = b[sel].mean(0), b[sel].std(0) + 1e-3
    tm = ms + strength * (md - ms)
    ts = ss + strength * (sd - ss)
    out = (a - ms) / ss * ts + tm
    return cv2.cvtColor(np.clip(out, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB)


def _blend(base: np.ndarray, face: np.ndarray, mask: np.ndarray) -> np.ndarray:
    m = mask[..., None]
    return np.clip(face.astype(np.float32) * m + base.astype(np.float32) * (1 - m), 0, 255).astype(np.uint8)


def _render_at(ident: Identity, pose: Pose, size, res_px: float, detail: float) -> np.ndarray:
    """Render a head and pass it through a 'generator' of res_px pixels across the face (down then up)."""
    img = background(size, ident.background)
    render_face(img, ident, pose, texture=detail > 0, detail=detail)
    h, w = size
    f = float(np.clip(res_px / (2.2 * pose.scale), 0.05, 1.0))
    if f < 1:
        small = cv2.resize(img, (max(int(w * f), 8), max(int(h * f), 8)), interpolation=cv2.INTER_AREA)
        img = cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
    return img


def manipulate_video(target_frames: list[Frame], target: Identity, poses: list[Pose], source: Identity,
                     method: str, rng: np.random.Generator, size=(256, 256), jpeg: int = 90,
                     other_poses: list[Pose] | None = None) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Fake versions of a real clip (the clip's clean frames and poses are needed to re-render).
    Returns the frames and, for each, the blending mask (0..1): where the face was manipulated."""
    out, masks = [], []
    ctrans = rng.uniform(0.45, 0.75)
    drift = np.zeros(3)
    for k, (fr, pose) in enumerate(zip(target_frames, poses)):
        base = fr.image                 # the clean render (before camera noise and JPEG)
        drift = 0.6 * drift + rng.normal(0, [0.8, 0.8, 0.015])
        if method == "deepfakes":
            gen = _render_at(source, pose, size, rng.uniform(56, 72), 0.0)
            mask = _inner_face_mask(fr.landmarks, size, (0.86, 0.92), jitter=drift)
            gen = _colour_transfer(gen, base, mask, ctrans)
            mask = _feather(mask, 0.06 * pose.scale)
            img = _blend(base, gen, mask)
        elif method == "faceswap":
            p0 = poses[0]
            still = Pose(pose.cx, pose.cy, pose.scale, pose.yaw, pose.pitch, pose.roll, mouth=p0.mouth * 0.3,
                         smile=p0.smile, blink=0.0, light=pose.light)
            gen = _render_at(source, still, size, rng.uniform(110, 140), 0.4)
            mask = _inner_face_mask(fr.landmarks, size, (0.9, 0.95), jitter=drift * [1, 1, 0.5])
            gen = _colour_transfer(gen, base, mask, ctrans * 0.5)
            gen = cv2.addWeighted(gen, 1.6, cv2.GaussianBlur(gen, (0, 0), 1.2), -0.6, 0)      # sharpened
            mask = _feather(mask, 0.015 * pose.scale)
            img = _blend(base, gen, mask)
        elif method == "face2face":
            q = other_poses[k] if other_poses else pose
            re = Pose(pose.cx, pose.cy, pose.scale, pose.yaw, pose.pitch, pose.roll, mouth=q.mouth, smile=q.smile,
                      blink=pose.blink, light=pose.light)
            gen = _render_at(target, re, size, rng.uniform(80, 100), 0.3)
            mask = _inner_face_mask(fr.landmarks, size, lower_only=True, jitter=drift)
            gen = _colour_transfer(gen, base, mask, 0.9)
            mask = _feather(mask, 0.05 * pose.scale)
            img = _blend(base, gen, mask)
        elif method == "neuraltextures":
            q = other_poses[k] if other_poses else pose
            re = Pose(pose.cx, pose.cy, pose.scale, pose.yaw, pose.pitch, pose.roll, mouth=q.mouth, smile=pose.smile,
                      blink=pose.blink, light=pose.light)
            img2 = background(size, target.background)
            render_face(img2, target, re, detail=0.2)
            h, w = size
            half = cv2.resize(img2, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
            up = cv2.resize(half, (w, h), interpolation=cv2.INTER_NEAREST).astype(np.float32)
            yy, xx = np.mgrid[0:h, 0:w]
            checker = ((yy + xx) % 2 * 2 - 1).astype(np.float32)[..., None] * rng.uniform(3, 6)
            gen = np.clip(cv2.GaussianBlur(up, (0, 0), 0.6) + checker, 0, 255).astype(np.uint8)
            mask = _inner_face_mask(fr.landmarks, size, lower_only=True, jitter=drift)
            mask = _feather(mask, 0.04 * pose.scale)
            img = _blend(base, gen, mask)
        else:
            raise ValueError(f"method must be one of {METHODS}")
        out.append(camera_finish(img, rng, noise=2.5, jpeg=jpeg))
        masks.append(mask)
    return out, masks


def self_blend(img: np.ndarray, box: tuple, rng: np.random.Generator, landmarks: dict | None = None) -> np.ndarray:
    """A self-blended fake from one real frame (SBI). Needs only the face box (landmarks optional)."""
    h, w = img.shape[:2]
    x0, y0, x1, y1 = box
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    fw, fh = (x1 - x0), (y1 - y0)
    src = img.astype(np.float32)
    # colour / contrast change
    src = (src - src.mean((0, 1))) * rng.uniform(0.85, 1.15) + src.mean((0, 1)) + rng.normal(0, 8, 3)
    src = np.clip(src, 0, 255).astype(np.uint8)
    hsv = cv2.cvtColor(src, cv2.COLOR_RGB2HSV).astype(np.int16)
    hsv[..., 0] = (hsv[..., 0] + int(rng.integers(-4, 5))) % 180
    src = cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2RGB)
    # small scale and shift around the face centre
    s = rng.uniform(0.95, 1.05)
    M = np.float32([[s, 0, (1 - s) * cx + rng.uniform(-0.03, 0.03) * fw],
                    [0, s, (1 - s) * cy + rng.uniform(-0.03, 0.03) * fh]])
    src = cv2.warpAffine(src, M, (w, h), borderMode=cv2.BORDER_REFLECT)
    if rng.random() < 0.5:
        src = cv2.GaussianBlur(src, (0, 0), rng.uniform(0.5, 1.5))
    else:
        src = cv2.addWeighted(src, 1.5, cv2.GaussianBlur(src, (0, 0), 1.0), -0.5, 0)
    # a deformed face-shaped mask
    m = np.zeros((h, w), np.float32)
    ax = (int(fw * rng.uniform(0.32, 0.45)), int(fh * rng.uniform(0.38, 0.5)))
    cv2.ellipse(m, (int(cx + rng.uniform(-0.04, 0.04) * fw), int(cy + rng.uniform(0.0, 0.1) * fh)), ax,
                rng.uniform(-10, 10), 0, 360, 1.0, -1)
    if rng.random() < 0.5:                       # random elastic deformation of the mask
        dx = cv2.GaussianBlur(rng.normal(0, 1, (h, w)).astype(np.float32), (0, 0), 12) * fw * 0.6
        dy = cv2.GaussianBlur(rng.normal(0, 1, (h, w)).astype(np.float32), (0, 0), 12) * fh * 0.6
        xx, yy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
        m = cv2.remap(m, xx + dx, yy + dy, cv2.INTER_LINEAR)
    m = _feather(m, rng.uniform(1.0, 0.08 * fw))
    m *= rng.uniform(0.7, 1.0)
    return _blend(img, src, m)
