"""Synthetic crowds seen from an elevated camera, with exact head annotations.

Each scene: a random elevated camera over a plaza (white marble with grey joints like the Haram's courtyards,
beige stone, asphalt or pavers), a building wall at the far end, pillars and barriers, and a crowd whose density
(people per square metre) varies smoothly over the plaza. Pilgrims wear white ihram, black or coloured abayas,
with dark hair, caps or hijabs; each casts a shadow. Painter's order handles occlusion, and a head counts as
annotated when at least a quarter of it is visible, as in the public datasets.

Video: the same, but people walk towards a gate whose throughput is limited, while the arrival rate rises,
so a queue builds up in front of the gate: the situation the rate-of-increase alarm is for.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .camera import HEAD_HEIGHT, HEAD_RADIUS, Camera

BACKGROUNDS = ("marble", "stone", "asphalt", "pavers")
TEX_RES = 0.05                    # metres per texture pixel
TEX_X = (-45.0, 45.0)
TEX_Y = (0.0, 110.0)

IHRAM = [(236, 236, 232), (242, 241, 236), (228, 229, 226), (246, 244, 240)]
ABAYA = [(25, 25, 28), (35, 32, 30), (45, 45, 50)]
COLOURED = [(40, 70, 160), (150, 40, 40), (40, 110, 60), (160, 140, 60), (90, 60, 120), (200, 120, 50),
            (60, 120, 170), (130, 130, 135)]
HAIR = [(20, 18, 16), (35, 28, 22), (55, 45, 35), (15, 15, 15)]
SKIN = [(205, 170, 140), (175, 130, 100), (130, 95, 70), (95, 70, 55)]


@dataclass
class Person:
    x: float
    y: float
    height: float = 1.7
    clothes: tuple = (236, 236, 232)
    head: tuple = (20, 18, 16)
    head_scale: float = 1.0


@dataclass
class Scene:
    camera: Camera
    background: str
    y_max: float
    sun: tuple            # ground direction of shadows (unit vector) and length factor
    texture_seed: int
    clutter: list = field(default_factory=list)   # (kind, x, y, params)


# ------------------------------------------------------------------------------------------------ textures

def _noise(shape, rng, sigma):
    n = rng.standard_normal(shape).astype(np.float32)
    return cv2.GaussianBlur(n, (0, 0), sigma) * sigma


def ground_texture(kind: str, rng: np.random.Generator) -> np.ndarray:
    """Top-down texture of the plaza (RGB uint8), TEX_RES metres per pixel over TEX_X x TEX_Y."""
    w = int((TEX_X[1] - TEX_X[0]) / TEX_RES)
    h = int((TEX_Y[1] - TEX_Y[0]) / TEX_RES)
    small = (h // 4, w // 4)
    low = cv2.resize(_noise(small, rng, 25), (w, h))
    low /= max(float(np.abs(low).max()), 1e-6)
    fine = rng.standard_normal((h, w)).astype(np.float32)
    if kind == "marble":
        base = np.array([226, 226, 222], np.float32)
        veins = np.abs(np.sin(cv2.resize(_noise(small, rng, 6), (w, h)) * 1.5))
        img = base + low[..., None] * 8 + fine[..., None] * 3 - (veins < 0.08)[..., None] * 18
        tile, joint, jc = 1.2, 2, (175, 175, 172)
    elif kind == "stone":
        base = np.array([196, 180, 152], np.float32)
        img = base + low[..., None] * 14 + fine[..., None] * 6
        tile, joint, jc = 0.6, 1, (160, 145, 120)
    elif kind == "asphalt":
        base = np.array([78, 78, 82], np.float32)
        img = base + low[..., None] * 10 + fine[..., None] * 9
        tile, joint, jc = 0, 0, None
    else:  # pavers
        base = np.array([150, 120, 110], np.float32)
        img = base + low[..., None] * 12 + fine[..., None] * 7
        tile, joint, jc = 0.3, 1, (120, 100, 90)
    img = np.clip(img, 0, 255).astype(np.uint8)
    if tile:
        step = int(round(tile / TEX_RES))
        for x in range(0, w, step):
            cv2.line(img, (x, 0), (x, h - 1), jc, joint)
        offset = step // 2 if kind == "pavers" else 0
        for y in range(0, h, step):
            cv2.line(img, (0, y), (w - 1, y), jc, joint)
        if offset:   # staggered bricks
            for y in range(0, h, 2 * step):
                img[y:y + step, :] = np.roll(img[y:y + step, :], offset, axis=1)
    if kind == "asphalt":   # painted lane lines
        for xm in rng.uniform(-30, 30, 3):
            x = int((xm - TEX_X[0]) / TEX_RES)
            cv2.line(img, (x, 0), (x, h - 1), (210, 210, 200), 3)
    return img


def tex_to_ground() -> np.ndarray:
    """Texture pixel -> ground metres."""
    return np.array([[TEX_RES, 0, TEX_X[0]], [0, TEX_RES, TEX_Y[0]], [0, 0, 1.0]])


def render_background(scene: Scene, rng: np.random.Generator) -> np.ndarray:
    cam = scene.camera
    trng = np.random.default_rng(scene.texture_seed)
    tex = ground_texture(scene.background, trng)
    H = cam.plane_to_image(0.0) @ tex_to_ground()
    img = cv2.warpPerspective(tex, H, (cam.width, cam.height), flags=cv2.INTER_AREA,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=(200, 200, 200))
    # the far wall: everything above the line Y = y_max
    pts, _ = cam.project(np.array([[-200.0, scene.y_max, 0.0], [200.0, scene.y_max, 0.0]]))
    v_base = float(np.mean(pts[:, 1]))
    wall_rows = int(np.clip(np.ceil(v_base), 0, cam.height))
    if wall_rows > 0:
        wall = np.empty((wall_rows, cam.width, 3), np.uint8)
        wall[:] = (205, 190, 160) if trng.random() < 0.7 else (220, 220, 215)
        # arches/columns with the perspective spacing of a 3 m bay at the wall's distance
        z = (scene.y_max * np.cos(np.radians(cam.pitch_deg)) + cam.height_m * np.sin(np.radians(cam.pitch_deg)))
        bay = max(int(cam.f * 3.0 / max(z, 1.0)), 6)
        col = max(bay // 5, 2)
        for x in range(int(trng.integers(0, bay)), cam.width, bay):
            cv2.rectangle(wall, (x, 0), (x + col, wall_rows), (170, 155, 125), -1)
            cy = max(wall_rows - int(bay * 1.4), 0)
            cv2.ellipse(wall, (x + col + (bay - col) // 2, cy), ((bay - col) // 2, bay // 2), 0, 180, 360,
                        (120, 105, 85), -1, cv2.LINE_AA)
            cv2.rectangle(wall, (x + col, cy), (x + bay, wall_rows), (120, 105, 85), -1)
        img[:wall_rows] = wall
    return img


# --------------------------------------------------------------------------------------------- sampling

def footprint(cam: Camera, y_max: float, margin: float = 2.0) -> np.ndarray:
    """Polygon (X, Y) of the ground seen by the camera, cut at y_max."""
    Hm = cam.image_to_plane(0.0)
    v0 = max(cam.horizon_v() + 5, 0.0)
    corners = np.array([[0, v0, 1], [cam.width, v0, 1], [cam.width, cam.height, 1], [0, cam.height, 1]], float)
    g = (Hm @ corners.T).T
    g = g[:, :2] / g[:, 2:3]
    g[:, 1] = np.clip(g[:, 1], 0.1, y_max)
    c = g.mean(axis=0)
    return c + (g - c) * (1 + margin / max(np.linalg.norm(g - c, axis=1).mean(), 1.0))


def density_field(rng, poly: np.ndarray, n_blobs: int = None):
    """A smooth random field over the ground: a base level plus Gaussian clusters (normalised later)."""
    n_blobs = n_blobs if n_blobs is not None else int(rng.integers(2, 8))
    xmin, ymin = poly.min(axis=0)
    xmax, ymax = poly.max(axis=0)
    centres = np.stack([rng.uniform(xmin, xmax, n_blobs), rng.uniform(ymin, ymax, n_blobs)], 1)
    sig = rng.uniform(2.5, 12.0, n_blobs)
    amp = rng.uniform(0.5, 2.5, n_blobs)
    base = rng.uniform(0.05, 0.6)

    def f(x, y):
        v = np.full(np.shape(x), base)
        for (cx, cy), s, a in zip(centres, sig, amp):
            v = v + a * np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * s * s))
        return v
    return f


def sample_positions(rng, poly: np.ndarray, mean_density: float, field_fn, min_gap: float = 0.32,
                     max_density: float = 7.0) -> np.ndarray:
    """People positions on the ground: an inhomogeneous Poisson draw thinned to a minimum spacing."""
    xmin, ymin = poly.min(axis=0)
    xmax, ymax = poly.max(axis=0)
    area = float(cv2.contourArea(poly.astype(np.float32)))
    n_target = int(rng.poisson(mean_density * area))
    if n_target == 0:
        return np.zeros((0, 2))
    m = max(int(n_target * 3), 200)
    cand = np.stack([rng.uniform(xmin, xmax, m), rng.uniform(ymin, ymax, m)], 1)
    path = poly.astype(np.float32).reshape(-1, 1, 2)
    inside = np.array([cv2.pointPolygonTest(path, (float(x), float(y)), False) >= 0 for x, y in cand])
    cand = cand[inside]
    dens = field_fn(cand[:, 0], cand[:, 1])
    dens = dens / max(float(dens.mean()), 1e-6) * mean_density
    dens = np.minimum(dens, max_density)
    keep = rng.random(len(cand)) < dens / max_density
    cand = cand[keep]
    rng.shuffle(cand)
    cell = min_gap
    grid: dict = {}
    out = []
    for x, y in cand:
        i, j = int(np.floor(x / cell)), int(np.floor(y / cell))
        ok = True
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                for (px, py) in grid.get((i + di, j + dj), ()):
                    if (px - x) ** 2 + (py - y) ** 2 < min_gap ** 2:
                        ok = False
                        break
                if not ok:
                    break
            if not ok:
                break
        if ok:
            grid.setdefault((i, j), []).append((x, y))
            out.append((x, y))
            if len(out) >= n_target:
                break
    return np.array(out).reshape(-1, 2)


def make_people(rng, xy: np.ndarray) -> list[Person]:
    people = []
    for x, y in xy:
        r = rng.random()
        if r < 0.55:
            clothes = IHRAM[rng.integers(len(IHRAM))]
        elif r < 0.75:
            clothes = ABAYA[rng.integers(len(ABAYA))]
        else:
            clothes = COLOURED[rng.integers(len(COLOURED))]
        h = rng.random()
        if clothes in ABAYA or (clothes in COLOURED and rng.random() < 0.3):
            head = (20, 20, 22) if rng.random() < 0.7 else (235, 235, 232)   # hijab
            scale = 1.15
        elif h < 0.65:
            head, scale = HAIR[rng.integers(len(HAIR))], 1.0
        elif h < 0.85:
            head, scale = SKIN[rng.integers(len(SKIN))], 0.95     # shaved after the rites
        else:
            head, scale = (240, 240, 238), 1.05                   # white cap
        people.append(Person(float(x), float(y), float(rng.uniform(1.55, 1.85)), tuple(int(c) for c in clothes),
                             tuple(int(c) for c in head), scale))
    return people


# ----------------------------------------------------------------------------------------------- render

def _shade(c, k):
    return tuple(int(np.clip(v * k, 0, 255)) for v in c)


def render_people(img: np.ndarray, cam: Camera, people: list[Person], sun: tuple, rng,
                  clutter: list | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Draw shadows, clutter and people (far to near). Returns (head points N x 2 of annotated heads,
    visibility of every person's head)."""
    h, w = img.shape[:2]
    if not people and not clutter:
        return np.zeros((0, 2)), np.zeros(0)
    # shadows first, as one darkening mask
    Hg = cam.plane_to_image(0.0)
    sdx, sdy, slen = sun
    shadow = np.zeros((h, w), np.uint8)
    t = np.linspace(0, 2 * np.pi, 10, endpoint=False)
    for p in people:
        L = p.height * slen
        cx, cy = p.x + sdx * L / 2, p.y + sdy * L / 2
        ex = np.stack([np.cos(t) * 0.22, np.sin(t) * L / 2], 1)
        ang = np.arctan2(sdy, sdx) - np.pi / 2
        Rm = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
        pts = ex @ Rm.T + [cx, cy]
        q = cv2.perspectiveTransform(pts.reshape(-1, 1, 2), Hg).reshape(-1, 2)
        if np.all(np.isfinite(q)) and q[:, 1].max() > 0 and q[:, 1].min() < h:
            cv2.fillPoly(shadow, [np.round(q * 4).astype(np.int32)], 255, cv2.LINE_AA, shift=2)
    if shadow.any():
        k = (1.0 - 0.42 * shadow.astype(np.float32) / 255.0)[..., None]
        img[:] = np.clip(img.astype(np.float32) * k, 0, 255).astype(np.uint8)

    objs = [("person", p.y, p) for p in people] + [("clutter", c[2], c) for c in (clutter or [])]
    objs.sort(key=lambda o: -o[1])     # far first
    ids = np.full((h, w), -1, np.int32)
    head_px = np.zeros((len(people), 3))  # u, v, radius
    index = {id(p): i for i, p in enumerate(people)}
    light = 1.0 if sdx > 0 else -1.0
    for kind, _, o in objs:
        if kind == "clutter":
            _draw_clutter(img, ids, cam, o)
            continue
        p: Person = o
        i = index[id(p)]
        top = p.height - HEAD_RADIUS * p.head_scale
        P = np.array([[p.x, p.y, 0.0], [p.x, p.y, 0.82 * p.height], [p.x, p.y, top]])
        uv, z = cam.project(P)
        if np.any(z <= 0.3):
            head_px[i] = (-1, -1, 0)
            continue
        (uf, vf), (us, vs), (uh, vh) = uv
        rh = cam.f * HEAD_RADIUS * p.head_scale / z[2]
        head_px[i] = (uh, vh, rh)
        if uh < -3 * rh or uh > w + 3 * rh or min(vh, vf) > h + 3 * rh or max(vh, vf) < -3 * rh:
            continue
        ws = cam.f * 0.24 / z[1]
        wf = cam.f * 0.16 / z[0]
        body = np.array([[us - ws, vs], [us + ws, vs], [uf + wf, vf], [uf - wf, vf]])
        bi = np.round(body * 4).astype(np.int32)
        cv2.fillConvexPoly(img, bi, p.clothes, cv2.LINE_AA, shift=2)
        cv2.fillConvexPoly(ids, np.round(body).astype(np.int32), i)
        # shading: the side away from the sun is darker
        half = body.copy()
        if light > 0:
            half[1, 0] = us
            half[2, 0] = uf
        else:
            half[0, 0] = us
            half[3, 0] = uf
        cv2.fillConvexPoly(img, np.round(half * 4).astype(np.int32), _shade(p.clothes, 0.78), cv2.LINE_AA, shift=2)
        # shoulders: an ellipse joining body and head
        cv2.ellipse(img, (int(us * 4), int(vs * 4)), (max(int(ws * 4), 1), max(int(rh * 2.4), 1)), 0, 0, 360,
                    p.clothes, -1, cv2.LINE_AA, shift=2)
        cv2.circle(img, (int(round(uh * 4)), int(round(vh * 4))), max(int(round(rh * 4)), 2), p.head, -1,
                   cv2.LINE_AA, shift=2)
        if rh >= 2.5:   # a highlight on top of the head
            cv2.circle(img, (int(round((uh - 0.3 * rh * light) * 4)), int(round((vh - 0.3 * rh) * 4))),
                       max(int(round(rh * 1.6)), 1), _shade(p.head, 1.35), -1, cv2.LINE_AA, shift=2)
        cv2.circle(ids, (int(round(uh)), int(round(vh))), max(int(round(rh)), 1), i, -1)

    vis = np.zeros(len(people))
    for i, (u, v, r) in enumerate(head_px):
        if r <= 0 or not (0 <= u < w and 0 <= v < h):
            continue
        rr = max(int(round(r)), 1)
        y0, y1 = max(int(v) - rr, 0), min(int(v) + rr + 1, h)
        x0, x1 = max(int(u) - rr, 0), min(int(u) + rr + 1, w)
        yy, xx = np.mgrid[y0:y1, x0:x1]
        disk = (xx - u) ** 2 + (yy - v) ** 2 <= rr * rr
        n = disk.sum()
        vis[i] = (ids[y0:y1, x0:x1][disk] == i).sum() / n if n else 0.0
    ok = vis >= 0.25
    return head_px[ok, :2].copy(), vis


def _draw_clutter(img, ids, cam: Camera, c):
    kind, x, y, prm = c
    if kind == "pillar":
        r, hgt = prm
        P = np.array([[x - r, y, 0], [x + r, y, 0], [x + r, y, hgt], [x - r, y, hgt]], float)
        uv, z = cam.project(P)
        if np.any(z <= 0.3):
            return
        cv2.fillConvexPoly(img, np.round(uv * 4).astype(np.int32), (200, 190, 170), cv2.LINE_AA, shift=2)
        mid = uv.copy()
        mid[1, 0] = mid[2, 0] = (uv[0, 0] + uv[1, 0]) / 2 + (uv[1, 0] - uv[0, 0]) * 0.15
        cv2.fillConvexPoly(img, np.round(mid * 4).astype(np.int32), (165, 155, 135), cv2.LINE_AA, shift=2)
        cv2.fillConvexPoly(ids, np.round(uv).astype(np.int32), -2)
    elif kind == "barrier":
        length, ang = prm
        dx, dy = np.cos(ang) * length / 2, np.sin(ang) * length / 2
        for zz in (0.5, 1.0):
            P = np.array([[x - dx, y - dy, zz], [x + dx, y + dy, zz]])
            uv, z = cam.project(P)
            if np.all(z > 0.3):
                cv2.line(img, tuple(np.round(uv[0]).astype(int)), tuple(np.round(uv[1]).astype(int)), (120, 120, 125),
                         max(int(cam.f * 0.05 / z.mean()), 1), cv2.LINE_AA)
        for t in np.linspace(-1, 1, max(int(length / 1.5), 2)):
            P = np.array([[x + dx * t, y + dy * t, 0.0], [x + dx * t, y + dy * t, 1.0]])
            uv, z = cam.project(P)
            if np.all(z > 0.3):
                cv2.line(img, tuple(np.round(uv[0]).astype(int)), tuple(np.round(uv[1]).astype(int)), (110, 110, 115),
                         max(int(cam.f * 0.04 / z.mean()), 1), cv2.LINE_AA)
    elif kind == "lamp":
        P = np.array([[x, y, 0.0], [x, y, 5.0]])
        uv, z = cam.project(P)
        if np.all(z > 0.3):
            cv2.line(img, tuple(np.round(uv[0]).astype(int)), tuple(np.round(uv[1]).astype(int)), (60, 60, 65),
                     max(int(cam.f * 0.12 / z.mean()), 1), cv2.LINE_AA)
            cv2.circle(img, tuple(np.round(uv[1]).astype(int)), max(int(cam.f * 0.25 / z[1]), 1), (240, 235, 210),
                       -1, cv2.LINE_AA)


def finish(img: np.ndarray, cam: Camera, rng, haze: float, brightness: float, noise: float, jpeg: int) -> np.ndarray:
    """Haze with distance, exposure, vignetting, sensor noise, JPEG."""
    h, w = img.shape[:2]
    f = img.astype(np.float32)
    rows = np.arange(h, dtype=np.float32)
    hv = cam.horizon_v()
    d = np.clip(1.0 - (rows - hv) / max(h - hv, 1.0), 0, 1) ** 2      # 1 near the horizon, 0 at the bottom
    f = f * (1 - haze * d[:, None, None]) + 225 * haze * d[:, None, None]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    vig = 1 - 0.25 * (((xx - w / 2) / w) ** 2 + ((yy - h / 2) / h) ** 2) * 2
    f = f * brightness * vig[..., None]
    f += rng.normal(0, noise, f.shape).astype(np.float32)
    out = np.clip(f, 0, 255).astype(np.uint8)
    ok, buf = cv2.imencode(".jpg", out[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, int(jpeg)])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)[:, :, ::-1].copy()


# ----------------------------------------------------------------------------------------- scene makers

def random_scene(rng, width=512, height=384, backgrounds=BACKGROUNDS, cam_height=(7.0, 18.0),
                 pitch=(35.0, 65.0), hfov=(50.0, 75.0), y_max=(20.0, 50.0)) -> Scene:
    cam = Camera.from_fov(width, height, rng.uniform(*hfov), rng.uniform(*cam_height), rng.uniform(*pitch))
    # keep the top edge at least 4 degrees below the horizon
    top_angle = cam.pitch_deg - np.degrees(np.arctan(cam.cy / cam.f))
    if top_angle < 4:
        cam.pitch_deg += 4 - top_angle
    bg = backgrounds[int(rng.integers(len(backgrounds)))]
    ang = rng.uniform(0, 2 * np.pi)
    scene = Scene(cam, bg, float(rng.uniform(*y_max)),
                  (float(np.cos(ang)), float(np.sin(ang)), float(rng.uniform(0.3, 1.2))), int(rng.integers(1 << 30)))
    poly = footprint(cam, scene.y_max, 0)
    xmin, ymin = poly.min(axis=0)
    xmax, ymax = poly.max(axis=0)
    for _ in range(int(rng.integers(0, 5))):
        kind = ["pillar", "barrier", "lamp"][int(rng.integers(3))]
        x, y = rng.uniform(xmin, xmax), rng.uniform(max(ymin, 2), ymax)
        prm = (rng.uniform(0.3, 0.6), rng.uniform(3, 6)) if kind == "pillar" else \
            (rng.uniform(3, 12), rng.uniform(0, np.pi)) if kind == "barrier" else ()
        scene.clutter.append((kind, float(x), float(y), prm))
    return scene


def render_image(rng, mean_density: float | None = None, **scene_kw) -> dict:
    """One synthetic crowd photo with its ground truth."""
    scene = random_scene(rng, **scene_kw)
    cam = scene.camera
    if mean_density is None:
        mean_density = 0.0 if rng.random() < 0.04 else float(np.exp(rng.uniform(np.log(0.15), np.log(5.0))))
    poly = footprint(cam, scene.y_max)
    xy = sample_positions(rng, poly, mean_density, density_field(rng, poly))
    people = make_people(rng, xy)
    img = render_background(scene, rng)
    heads, vis = render_people(img, cam, people, scene.sun, rng, scene.clutter)
    img = finish(img, cam, rng, haze=rng.uniform(0, 0.35), brightness=rng.uniform(0.8, 1.1),
                 noise=rng.uniform(1.5, 6), jpeg=int(rng.integers(55, 92)))
    return {"image": img, "heads": heads.astype(np.float32), "camera": cam, "people_xy": xy.astype(np.float32),
            "visible": vis.astype(np.float32), "background": scene.background, "mean_density": mean_density,
            "y_max": scene.y_max}


# -------------------------------------------------------------------------------------------------- video

def simulate_gate_queue(rng, cam: Camera, y_max: float, seconds: float = 90.0, fps: float = 2.0,
                        arrival=(0.4, 6.0), gate_capacity: float = 1.6, gate_width: float = 3.0, gate_y: float = 16.0):
    """People enter near the camera and walk to a gate at the far end. The gate lets through only
    gate_capacity people per second while the arrival rate ramps up, so a queue (and density) builds.
    Yields (t, positions N x 2, person ids N) per frame."""
    dt = 1.0 / fps
    poly = footprint(cam, y_max, 0)
    xmin, ymin = poly.min(axis=0)
    xmax, _ = poly.max(axis=0)
    gate = np.array([0.0, gate_y])
    xspan = min(max(abs(xmin), abs(xmax)), 12.0)
    pos = np.zeros((0, 2))
    ids = np.zeros(0, np.int64)
    next_id = 0
    credit = 0.0
    steps = int(seconds * fps)
    for k in range(steps):
        t = k * dt
        lam = arrival[0] + (arrival[1] - arrival[0]) * min(t / (seconds * 0.75), 1.0)
        n_new = rng.poisson(lam * dt)
        if n_new:
            y0 = max(ymin, 1.0)
            new = np.stack([rng.uniform(-xspan * 0.8, xspan * 0.8, n_new), rng.uniform(y0, y0 + 2.5, n_new)], 1)
            pos = np.vstack([pos, new])
            ids = np.concatenate([ids, np.arange(next_id, next_id + n_new)])
            next_id += n_new
        if len(pos):
            d = gate - pos
            dist = np.linalg.norm(d, axis=1, keepdims=True) + 1e-6
            # local density from neighbours within 1 m (Weidmann's speed-density relation)
            from scipy.spatial import cKDTree
            tree = cKDTree(pos)
            n_near = np.array([len(x) for x in tree.query_ball_point(pos, 1.0)]) - 1
            rho = np.maximum(n_near / np.pi, 0.05)
            v = 1.34 * np.clip(1 - np.exp(-1.913 * (1 / rho - 1 / 5.4)), 0.0, 1.0)
            step = d / dist * v[:, None] * dt + rng.normal(0, 0.05, pos.shape)
            pos = pos + step
            # the gate: people within 1 m of it may leave, at most gate_capacity per second
            credit += gate_capacity * dt
            at_gate = np.where((np.abs(pos[:, 0] - gate[0]) < gate_width / 2) & (pos[:, 1] > gate[1] - 1.0))[0]
            n_out = min(int(credit), len(at_gate))
            if n_out:
                pos = np.delete(pos, at_gate[:n_out], axis=0)
                ids = np.delete(ids, at_gate[:n_out])
                credit -= n_out
            credit = min(credit, 3.0)
            # nobody walks through the gate's wall or overlaps (a few relaxation passes)
            pos[:, 1] = np.minimum(pos[:, 1], gate[1] + 0.3)
            for _ in range(3):
                tree = cKDTree(pos)
                pairs = tree.query_pairs(0.36, output_type="ndarray")
                if len(pairs) == 0:
                    break
                a, b = pairs[:, 0], pairs[:, 1]
                diff = pos[a] - pos[b]
                dd = np.linalg.norm(diff, axis=1, keepdims=True) + 1e-6
                push = diff / dd * (0.36 - dd) / 2
                np.add.at(pos, a, push)
                np.add.at(pos, b, -push)
        yield t, pos.copy(), ids.copy()


def render_video(rng, seconds: float = 90.0, fps: float = 2.0, width: int = 640, height: int = 480,
                 background: str = "marble"):
    """A fixed-camera clip of a queue building up at a gate. Returns (frames, per-frame head points,
    per-frame ground positions, camera, y_max, gate)."""
    cam = Camera.from_fov(width, height, 64.0, 10.0, 47.0)
    gate_y = 16.0
    scene = Scene(cam, background, 30.0, (0.6, 0.8, 0.7), int(rng.integers(1 << 30)))
    scene.clutter = [("pillar", -2.1, gate_y + 0.6, (0.45, 4.0)), ("pillar", 2.1, gate_y + 0.6, (0.45, 4.0)),
                     ("barrier", -8.5, gate_y + 0.6, (12.0, 0.0)), ("barrier", 8.5, gate_y + 0.6, (12.0, 0.0))]
    bg = render_background(scene, rng)
    frames, heads, grounds = [], [], []
    identity_rng = np.random.default_rng(int(rng.integers(1 << 30)))
    looks: list = []
    for t, pos, pid in simulate_gate_queue(rng, cam, scene.y_max, seconds, fps, gate_y=gate_y):
        need = int(pid.max()) + 1 if len(pid) else 0
        while len(looks) < need:                 # each person keeps the same look in every frame
            looks.extend(make_people(identity_rng, np.zeros((500, 2))))
        people = [Person(float(x), float(y), looks[i].height, looks[i].clothes, looks[i].head, looks[i].head_scale)
                  for i, (x, y) in zip(pid, pos)]
        img = bg.copy()
        h_pts, _ = render_people(img, cam, people, scene.sun, rng, scene.clutter)
        img = finish(img, cam, rng, haze=0.12, brightness=1.0, noise=2.5, jpeg=85)
        frames.append(img)
        heads.append(h_pts.astype(np.float32))
        grounds.append(pos.astype(np.float32))
    return frames, heads, grounds, cam, scene.y_max
