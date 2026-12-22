"""Synthetic talking-head videos of made-up people (no real person's face is used anywhere in this repo).

A face is an ellipsoid with eyes, brows, nose, mouth, ears, hair, optional beard, glasses, cap or hijab. Feature
points live on the ellipsoid, so turning the head (yaw / pitch / roll) moves them the way a real head does. The skin
is lit by a light direction (Lambert shading on the ellipsoid normals) and has a fine pore texture, which matters:
face-swap generators lose exactly that fine detail. A video is a sequence of frames with smooth head motion,
blinks and talking (the mouth opens and closes).

render_frame returns the image, the face box and 2D landmarks (eye corners, nose tip, mouth corners, chin, and the
face outline), which the manipulations and the self-blended training images use.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

SKIN = [(236, 201, 176), (224, 182, 150), (198, 150, 116), (170, 120, 90), (140, 98, 72), (110, 76, 56),
        (90, 62, 46)]
HAIR = [(25, 20, 18), (45, 32, 24), (80, 56, 36), (120, 90, 60), (160, 130, 90), (110, 110, 110), (200, 200, 200)]
IRIS = [(60, 40, 25), (90, 60, 35), (70, 90, 60), (60, 90, 130), (40, 30, 25)]
CLOTH = [(30, 40, 90), (150, 30, 40), (40, 40, 45), (230, 230, 228), (60, 110, 70), (200, 160, 60), (90, 60, 120)]


@dataclass
class Identity:
    skin: tuple
    face_w: float          # half-width / half-height ratio
    jaw: float             # chin narrowness (0 round .. 1 pointy)
    eye_dx: float
    eye_size: float
    iris: tuple
    brow: float
    brow_col: tuple
    nose_len: float
    nose_w: float
    mouth_w: float
    lip: tuple
    hair: str              # none | short | long | curly | cap | hijab
    hair_col: tuple
    beard: str             # none | stubble | full
    glasses: bool
    cloth: tuple
    texture_seed: int
    background: int


def random_identity(rng: np.random.Generator) -> Identity:
    skin = SKIN[int(rng.integers(len(SKIN)))]
    skin = tuple(int(np.clip(c + rng.normal(0, 6), 0, 255)) for c in skin)
    hair_col = HAIR[int(rng.integers(len(HAIR)))]
    lip = tuple(int(np.clip(c * rng.uniform(0.7, 0.85) + d, 0, 255)) for c, d in zip(skin, (25, -5, -5)))
    return Identity(
        skin=skin, face_w=float(rng.uniform(0.70, 0.84)), jaw=float(rng.uniform(0.15, 0.6)),
        eye_dx=float(rng.uniform(0.33, 0.42)), eye_size=float(rng.uniform(0.85, 1.15)),
        iris=IRIS[int(rng.integers(len(IRIS)))], brow=float(rng.uniform(0.6, 1.4)),
        brow_col=tuple(int(c * 0.8) for c in hair_col), nose_len=float(rng.uniform(0.85, 1.2)),
        nose_w=float(rng.uniform(0.8, 1.25)), mouth_w=float(rng.uniform(0.85, 1.2)), lip=lip,
        hair=["none", "short", "short", "long", "curly", "cap", "hijab"][int(rng.integers(7))], hair_col=hair_col,
        beard=["none", "none", "none", "stubble", "full"][int(rng.integers(5))], glasses=bool(rng.random() < 0.2),
        cloth=CLOTH[int(rng.integers(len(CLOTH)))], texture_seed=int(rng.integers(1 << 30)),
        background=int(rng.integers(1 << 30)))


@dataclass
class Pose:
    cx: float              # face centre in the frame (pixels)
    cy: float
    scale: float           # face half-height in pixels
    yaw: float = 0.0       # degrees
    pitch: float = 0.0
    roll: float = 0.0
    mouth: float = 0.0     # 0 closed .. 1 wide open
    smile: float = 0.0
    blink: float = 0.0     # 0 open .. 1 closed
    light: tuple = (-0.4, -0.5, 0.75)


@dataclass
class Frame:
    image: np.ndarray
    box: tuple             # x0, y0, x1, y1 of the face (forehead to chin, ear to ear)
    landmarks: dict = field(default_factory=dict)
    face_mask: np.ndarray | None = None


# ------------------------------------------------------------------------------------------------ geometry

def _rot(yaw, pitch, roll):
    y, p, r = np.radians([yaw, pitch, roll])
    Ry = np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]])
    Rx = np.array([[1, 0, 0], [0, np.cos(p), -np.sin(p)], [0, np.sin(p), np.cos(p)]])
    Rz = np.array([[np.cos(r), -np.sin(r), 0], [np.sin(r), np.cos(r), 0], [0, 0, 1]])
    return Rz @ Rx @ Ry


class Head:
    """Maps face coordinates (x right, y down, in units of the face half-height; z towards the camera) to pixels."""

    def __init__(self, ident: Identity, pose: Pose):
        self.i, self.p = ident, pose
        self.R = _rot(pose.yaw, pose.pitch, pose.roll)
        self.a = ident.face_w          # half-width
        self.depth = 0.75

    def surface(self, x, y):
        """z of the face surface at (x, y) (an ellipsoid, a little flatter at the front)."""
        q = 1 - (np.asarray(x) / self.a) ** 2 - np.asarray(y) ** 2
        return self.depth * np.sqrt(np.clip(q, 0.0, 1.0))

    def project(self, pts) -> tuple[np.ndarray, np.ndarray]:
        P = np.atleast_2d(np.asarray(pts, np.float64))
        if P.shape[1] == 2:
            P = np.column_stack([P, self.surface(P[:, 0], P[:, 1])])
        Q = P @ self.R.T
        uv = np.column_stack([self.p.cx + Q[:, 0] * self.p.scale, self.p.cy + Q[:, 1] * self.p.scale])
        return uv, Q[:, 2]


def _poly(img, pts, col, shift=2):
    cv2.fillPoly(img, [np.round(np.asarray(pts) * (1 << shift)).astype(np.int32)], col, cv2.LINE_AA, shift=shift)


def _line(img, pts, col, th):
    pts = np.round(np.asarray(pts) * 4).astype(np.int32)
    cv2.polylines(img, [pts], False, col, max(int(th), 1), cv2.LINE_AA, shift=2)


def _shade(c, k):
    return tuple(int(np.clip(v * k, 0, 255)) for v in c)


def background(size: tuple[int, int], seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    h, w = size
    kind = int(rng.integers(4))
    c1 = rng.integers(40, 220, 3).astype(np.float32)
    c2 = np.clip(c1 + rng.normal(0, 40, 3), 0, 255)
    t = np.linspace(0, 1, h, dtype=np.float32)[:, None, None]
    img = c1 * (1 - t) + c2 * t + np.zeros((h, w, 3), np.float32)
    if kind == 1:      # a door / window frame
        x0 = int(rng.integers(0, w // 2))
        cv2.rectangle(img, (x0, int(h * 0.1)), (x0 + w // 3, h), tuple(float(v) for v in c2 * 0.7), -1)
    elif kind == 2:    # shelves
        for y in range(int(h * 0.2), h, int(h * 0.18)):
            cv2.rectangle(img, (0, y), (w, y + 5), tuple(float(v) for v in c1 * 0.6), -1)
    elif kind == 3:    # out-of-focus blobs
        for _ in range(8):
            cv2.circle(img, (int(rng.integers(w)), int(rng.integers(h))), int(rng.integers(10, 50)),
                       tuple(float(v) for v in rng.integers(60, 240, 3)), -1)
        img = cv2.GaussianBlur(img, (0, 0), 8)
    img += cv2.GaussianBlur(rng.normal(0, 6, (h, w, 3)).astype(np.float32), (0, 0), 2)
    return np.clip(img, 0, 255).astype(np.uint8)


# ------------------------------------------------------------------------------------------------- render

def render_face(img: np.ndarray, ident: Identity, pose: Pose, texture: bool = True,
                detail: float = 1.0) -> tuple[dict, np.ndarray]:
    """Draw the head on img (in place). Returns landmarks and the skin mask of the face.
    detail < 1 removes fine texture (what a low-capacity face generator does)."""
    h, w = img.shape[:2]
    head = Head(ident, pose)
    s = pose.scale
    L = np.array(pose.light, np.float64)
    L = L / np.linalg.norm(L)
    a = head.a

    # neck and shoulders
    nb, _ = head.project(np.array([[-0.38, 0.75, 0.0], [0.38, 0.75, 0.0]]))
    sh_y = pose.cy + 1.6 * s
    neck = np.array([nb[0], nb[1], [nb[1][0] + 0.05 * s, sh_y], [nb[0][0] - 0.05 * s, sh_y]])
    _poly(img, neck, _shade(ident.skin, 0.8))
    body = np.array([[pose.cx - 1.6 * s, h + 5], [pose.cx - 1.2 * s, sh_y - 0.05 * s], [pose.cx + 1.2 * s, sh_y - 0.05 * s],
                     [pose.cx + 1.6 * s, h + 5]])
    _poly(img, body, ident.cloth)

    # back hair / hijab behind the head
    if ident.hair in ("long", "hijab", "curly"):
        col = ident.hair_col if ident.hair != "hijab" else _hijab_colour(ident)
        uv, _ = head.project(np.array([[0.0, 0.1, -0.2]]))
        ax = (int(a * s * (1.45 if ident.hair != "curly" else 1.3)), int(s * (1.25 if ident.hair == "long" else 1.15)))
        cy = uv[0][1] + (0.35 * s if ident.hair == "long" else 0.1 * s)
        cv2.ellipse(img, (int(uv[0][0] * 4), int(cy * 4)), (ax[0] * 4, ax[1] * 4), pose.roll, 0, 360, col, -1,
                    cv2.LINE_AA, shift=2)

    # ears
    for side in (-1, 1):
        uv, z = head.project(np.array([[side * a * 0.98, 0.0, -0.05]]))
        if ident.hair != "hijab":
            vis = 1.0 if side * np.sin(np.radians(pose.yaw)) <= 0.25 else 0.6
            cv2.ellipse(img, (int(uv[0][0] * 4), int(uv[0][1] * 4)), (int(0.14 * s * 4 * vis), int(0.24 * s * 4)), pose.roll,
                        0, 360, _shade(ident.skin, 0.85), -1, cv2.LINE_AA, shift=2)

    # face: outline from the ellipsoid silhouette, jaw narrowed towards the chin
    t = np.linspace(0, 2 * np.pi, 72, endpoint=False)
    yy = np.sin(t)
    narrow = 1 - ident.jaw * np.clip(yy, 0, 1) ** 2 * 0.45
    outline3 = np.column_stack([a * np.cos(t) * narrow, yy * 1.0, np.zeros_like(t)])
    # silhouette: rotate the contour of the ellipsoid's widest section (approximation)
    uv_out, _ = head.project(outline3)
    face_mask = np.zeros((h, w), np.uint8)
    cv2.fillPoly(face_mask, [np.round(uv_out * 4).astype(np.int32)], 255, cv2.LINE_AA, shift=2)
    # Lambert shading with normals of the ellipsoid, evaluated per pixel inside the face
    ys, xs = np.nonzero(face_mask)
    if len(xs):
        Rt = head.R.T
        pix = np.column_stack([(xs - pose.cx) / s, (ys - pose.cy) / s])
        # back-rotate the view ray: approximate the surface point by inverting the 2D rotation only
        P = np.column_stack([pix, np.zeros(len(pix))]) @ Rt.T
        x3, y3 = P[:, 0], P[:, 1]
        z3 = head.surface(x3, y3)
        n = np.column_stack([x3 / (a * a), y3, z3 / (head.depth ** 2)])
        n = n @ head.R.T
        n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-9
        lam = np.clip(n @ L, 0, 1)
        shade = 0.45 + 0.65 * lam
        col = np.array(ident.skin, np.float32)[None, :] * shade[:, None]
        if texture and detail > 0:
            trng = np.random.default_rng(ident.texture_seed)
            pores = trng.normal(0, 1, (512, 512)).astype(np.float32)
            pores = (pores - cv2.GaussianBlur(pores, (0, 0), 1.5)) * 4.5 * detail
            u = np.clip(((x3 + 1) * 255).astype(int), 0, 511)
            v = np.clip(((y3 + 1) * 255).astype(int), 0, 511)
            col += pores[v, u][:, None]
        alpha = face_mask[ys, xs].astype(np.float32)[:, None] / 255.0
        img[ys, xs] = np.clip(img[ys, xs] * (1 - alpha) + col * alpha, 0, 255).astype(np.uint8)

    lm = {}
    # beard
    if ident.beard != "none":
        bx = np.linspace(-a * 0.85, a * 0.85, 24)
        top = np.column_stack([bx, 0.38 + 0.12 * (bx / a) ** 2])
        bot_t = np.linspace(0, np.pi, 24)
        bot = np.column_stack([a * 0.9 * np.cos(bot_t) * (1 - ident.jaw * 0.4), 0.98 * np.sin(bot_t) + 0.02])
        pts, z = head.project(np.vstack([top, bot]))
        if ident.beard == "full":
            _poly(img, pts, _shade(ident.hair_col, 1.1))
        else:
            m = np.zeros((h, w), np.uint8)
            cv2.fillPoly(m, [np.round(pts).astype(np.int32)], 255)
            rng = np.random.default_rng(ident.texture_seed + 1)
            dots = (rng.random((h, w)) < 0.25) & (m > 0) & (face_mask > 0)
            img[dots] = (img[dots] * 0.6).astype(np.uint8)

    # eyes
    for side, name in ((-1, "left"), (1, "right")):
        ex, ey = side * ident.eye_dx, -0.12
        ew, eh = 0.13 * ident.eye_size, 0.065 * ident.eye_size * (1 - 0.92 * pose.blink)
        tt = np.linspace(0, 2 * np.pi, 20, endpoint=False)
        eye2 = np.column_stack([ex + ew * np.cos(tt), ey + eh * np.sin(tt) * np.where(np.sin(tt) < 0, 1.2, 0.8)])
        uv, z = head.project(eye2)
        if z.mean() <= 0.05:
            continue
        _poly(img, uv, (235, 232, 228) if pose.blink < 0.8 else _shade(ident.skin, 0.8))
        if pose.blink < 0.8:
            gaze = np.array([[ex + 0.01 * np.sin(np.radians(pose.yaw)), ey + 0.005]])
            c, _ = head.project(gaze)
            r_iris = 0.055 * ident.eye_size * s
            m = np.zeros((h, w), np.uint8)
            cv2.fillPoly(m, [np.round(uv * 4).astype(np.int32)], 255, cv2.LINE_AA, shift=2)
            tmp = img.copy()
            cv2.circle(tmp, (int(c[0][0] * 4), int(c[0][1] * 4)), int(r_iris * 4), ident.iris, -1, cv2.LINE_AA, shift=2)
            cv2.circle(tmp, (int(c[0][0] * 4), int(c[0][1] * 4)), int(r_iris * 0.45 * 4), (15, 12, 10), -1, cv2.LINE_AA,
                       shift=2)
            cv2.circle(tmp, (int((c[0][0] + r_iris * 0.3) * 4), int((c[0][1] - r_iris * 0.3) * 4)), max(int(r_iris * 0.6), 1),
                       (250, 250, 250), -1, cv2.LINE_AA, shift=2)
            k = (m > 0)[..., None]
            img[:] = np.where(k, tmp, img)
        # upper lid line
        lid = eye2[10:] if True else eye2
        uvl, _ = head.project(np.vstack([eye2[10:], eye2[:1]]))
        _line(img, uvl, (40, 30, 28), max(0.025 * s, 1))
        corners, _ = head.project(np.array([[ex - ew, ey], [ex + ew, ey]]))
        lm[f"{name}_eye"] = corners.mean(axis=0)
        # brow
        bx = np.linspace(ex - ew * 1.2, ex + ew * 1.2, 8)
        by = ey - 0.13 - 0.03 * np.sin(np.linspace(0, np.pi, 8)) + 0.01 * pose.smile
        uvb, zb = head.project(np.column_stack([bx, by]))
        if zb.mean() > 0.05:
            _line(img, uvb, ident.brow_col, max(0.035 * s * ident.brow, 1))

    # nose: a shaded ridge and nostrils
    nl = 0.30 * ident.nose_len
    ridge2 = np.array([[0.0, -0.05], [0.0, -0.05 + nl]])
    uvr, _ = head.project(np.column_stack([ridge2, [head.surface(0, -0.05) + 0.02, head.surface(0, -0.05 + nl) + 0.12]]))
    side = 1 if pose.light[0] > 0 else -1
    _line(img, uvr + np.array([side * -0.03 * s, 0]), _shade(ident.skin, 0.82), max(0.03 * s, 1))
    nos = np.array([[-0.07 * ident.nose_w, -0.05 + nl + 0.02], [0.07 * ident.nose_w, -0.05 + nl + 0.02]])
    uvn, zn = head.project(np.column_stack([nos, [head.surface(0, nl) + 0.05] * 2]))
    for p in uvn:
        cv2.ellipse(img, (int(p[0] * 4), int(p[1] * 4)), (max(int(0.035 * s * 4), 1), max(int(0.02 * s * 4), 1)),
                    pose.roll, 0, 360, _shade(ident.skin, 0.55), -1, cv2.LINE_AA, shift=2)
    tip, _ = head.project(np.array([[0.0, -0.05 + nl, head.surface(0, nl) + 0.12]]))
    lm["nose"] = tip[0]

    # mouth
    my = 0.47
    mw = 0.2 * ident.mouth_w
    op = 0.09 * pose.mouth
    sm = 0.04 * pose.smile
    xs_ = np.linspace(-mw, mw, 16)
    up = np.column_stack([xs_, my - 0.025 - 0.015 * np.cos(xs_ / mw * np.pi / 2) - sm * (xs_ / mw) ** 2])
    mid_top = np.column_stack([xs_[::-1], my - sm * (xs_[::-1] / mw) ** 2 - op * 0.3 * np.cos(xs_[::-1] / mw * np.pi / 2)])
    mid_bot = np.column_stack([xs_, my - sm * (xs_ / mw) ** 2 + op * np.cos(xs_ / mw * np.pi / 2)])
    low = np.column_stack([xs_[::-1], my + op + 0.045 * np.cos(xs_[::-1] / mw * np.pi / 2) - sm * (xs_[::-1] / mw) ** 2])
    uv_up, zm = head.project(np.vstack([up, mid_top]))
    if zm.mean() > 0.05:
        if op > 0.01:
            uv_in, _ = head.project(np.vstack([mid_top[::-1], mid_bot[::-1]]))
            _poly(img, uv_in, (60, 20, 25))
            teeth = np.column_stack([xs_ * 0.8, my - op * 0.25 + 0.015 + 0 * xs_])
            uvt, _ = head.project(np.vstack([mid_top[::-1] * [0.8, 1] + [0, 0.005], teeth[::-1]]))
            _poly(img, uvt, (225, 222, 215))
        _poly(img, uv_up, ident.lip)
        uv_low, _ = head.project(np.vstack([mid_bot, low]))
        _poly(img, uv_low, _shade(ident.lip, 1.08))
        corners, _ = head.project(np.array([[-mw, my], [mw, my]]))
        lm["mouth_left"], lm["mouth_right"] = corners[0], corners[1]

    # front hair / cap / hijab
    if ident.hair in ("short", "long", "curly"):
        tt = np.linspace(np.pi * 1.05, np.pi * 1.95, 24)
        top = np.column_stack([a * 1.04 * np.cos(tt), 1.05 * np.sin(tt), np.zeros_like(tt) + 0.1])
        fringe = np.column_stack([np.linspace(a * 0.95, -a * 0.95, 12), -0.55 - 0.08 * np.sin(np.linspace(0, 6 * np.pi, 12)),
                                  np.full(12, 0.5)])
        uvh, _ = head.project(np.vstack([top, fringe]))
        _poly(img, uvh, ident.hair_col)
    elif ident.hair == "cap":
        tt = np.linspace(np.pi, 2 * np.pi, 24)
        cap = np.column_stack([a * 1.08 * np.cos(tt), 0.9 * np.sin(tt) - 0.15, np.full(24, 0.2)])
        brim = np.array([[a * 0.9, -0.42, 0.6], [-a * 0.9, -0.42, 0.6], [-a * 0.7, -0.38, 1.0], [a * 0.7, -0.38, 1.0]])
        uvc, _ = head.project(cap)
        _poly(img, uvc, ident.cloth)
        uvb, _ = head.project(brim)
        _poly(img, uvb, _shade(ident.cloth, 0.75))
    elif ident.hair == "hijab":
        col = _hijab_colour(ident)
        tt = np.linspace(np.pi * 0.95, np.pi * 2.05, 30)
        frame3 = np.column_stack([a * 1.18 * np.cos(tt), 1.12 * np.sin(tt) - 0.05, np.full(30, 0.0)])
        inner = np.column_stack([a * 0.95 * np.cos(tt[::-1]), 0.98 * np.sin(tt[::-1]) - 0.02, np.full(30, 0.3)])
        uvj, _ = head.project(np.vstack([frame3, inner]))
        _poly(img, uvj, col)
        for side in (-1, 1):
            band = np.array([[side * a * 0.95, -0.1, 0.2], [side * a * 1.2, -0.1, 0.0], [side * a * 1.3, 1.2, -0.1],
                             [side * a * 0.75, 1.05, 0.1]])
            uvs, _ = head.project(band)
            _poly(img, uvs, col)

    # glasses
    if ident.glasses:
        for side in (-1, 1):
            c, z = head.project(np.array([[side * ident.eye_dx, -0.11, 0.85]]))
            if z[0] > 0.05:
                cv2.ellipse(img, (int(c[0][0] * 4), int(c[0][1] * 4)), (int(0.17 * s * 4), int(0.12 * s * 4)), pose.roll,
                            0, 360, (30, 30, 35), max(int(0.022 * s), 1), cv2.LINE_AA, shift=2)
        br, _ = head.project(np.array([[-ident.eye_dx + 0.17, -0.12, 0.9], [ident.eye_dx - 0.17, -0.12, 0.9]]))
        _line(img, br, (30, 30, 35), max(0.02 * s, 1))

    chin, _ = head.project(np.array([[0.0, 1.0, 0.1]]))
    lm["chin"] = chin[0]
    lm["outline"] = uv_out
    return lm, face_mask


def _hijab_colour(ident: Identity):
    r = ident.texture_seed % 5
    return [(30, 30, 35), (235, 235, 232), (120, 40, 60), (40, 60, 110), (150, 130, 110)][r]


def face_box(lm: dict, pad: float = 0.0) -> tuple[int, int, int, int]:
    o = lm["outline"]
    x0, y0 = o.min(axis=0)
    x1, y1 = o.max(axis=0)
    w, h = x1 - x0, y1 - y0
    return (int(x0 - pad * w), int(y0 - pad * h), int(x1 + pad * w), int(y1 + pad * h))


def camera_finish(img: np.ndarray, rng, noise: float = 3.0, blur: float = 0.0, jpeg: int = 90) -> np.ndarray:
    f = img.astype(np.float32)
    if blur > 0:
        f = cv2.GaussianBlur(f, (0, 0), blur)
    f += rng.normal(0, noise, f.shape).astype(np.float32)
    out = np.clip(f, 0, 255).astype(np.uint8)
    ok, buf = cv2.imencode(".jpg", out[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, int(jpeg)])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)[:, :, ::-1].copy()


def pose_track(rng, n: int, size: tuple[int, int]) -> list[Pose]:
    """Smooth head motion, blinks and talking over n frames (25 fps-like spacing, sampled every 4th frame)."""
    h, w = size
    scale = rng.uniform(0.22, 0.32) * h
    cx0, cy0 = rng.uniform(0.38, 0.62) * w, rng.uniform(0.40, 0.52) * h
    ph = rng.uniform(0, 2 * np.pi, 6)
    amp = np.array([rng.uniform(5, 22), rng.uniform(2, 8), rng.uniform(1, 7)])
    light = (float(rng.uniform(-0.8, 0.8)), float(rng.uniform(-0.8, 0.1)), 0.7)
    out = []
    blink_at = set(rng.choice(n, size=max(1, n // 8), replace=False).tolist())
    for k in range(n):
        t = k / max(n - 1, 1)
        out.append(Pose(cx=cx0 + 6 * np.sin(2 * np.pi * t + ph[0]), cy=cy0 + 4 * np.sin(2 * np.pi * t * 0.7 + ph[1]),
                        scale=scale * (1 + 0.03 * np.sin(2 * np.pi * t + ph[2])),
                        yaw=amp[0] * np.sin(2 * np.pi * t + ph[3]), pitch=amp[1] * np.sin(2 * np.pi * t * 1.3 + ph[4]),
                        roll=amp[2] * np.sin(2 * np.pi * t * 0.9 + ph[5]),
                        mouth=float(np.clip(0.5 + 0.6 * np.sin(k * 1.7 + ph[0]) * rng.uniform(0.5, 1), 0, 1)),
                        smile=float(rng.uniform(0, 0.6)) if k == 0 else out[-1].smile,
                        blink=1.0 if k in blink_at else 0.0, light=light))
    return out


def render_frame(ident: Identity, pose: Pose, size=(256, 256), rng=None, finish: bool = True, jpeg: int = 90,
                 detail: float = 1.0) -> Frame:
    rng = rng or np.random.default_rng(0)
    img = background(size, ident.background)
    lm, mask = render_face(img, ident, pose, detail=detail)
    if finish:
        img = camera_finish(img, rng, noise=2.5, jpeg=jpeg)
    return Frame(img, face_box(lm), lm, mask)
