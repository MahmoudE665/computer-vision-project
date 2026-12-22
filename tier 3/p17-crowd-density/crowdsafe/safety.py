"""From a density map to people per square metre, safety levels, and the rate-of-increase alarm.

Every 8 x 8 pixel cell of the density map is placed on the head plane (1.6 m above the ground) with the camera
calibration, so it has a position in metres and an area in square metres. Cells are pooled into square zones on
the ground (3 m x 3 m by default). A zone's density is its people divided by its visible area.

Default levels (change them for your site with --levels):
  SAFE          below 2 people / m^2
  CAUTION       2 to 4 people / m^2   (crowd flow peaks at roughly 2-3 people / m^2 and then slows down)
  OVERCROWDED   4 or more people / m^2
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import cv2
import numpy as np

from .camera import HEAD_HEIGHT, Camera

LEVEL_NAMES = ("SAFE", "CAUTION", "OVERCROWDED")
LEVEL_RGB = {"SAFE": (10, 172, 35), "CAUTION": (251, 179, 21), "OVERCROWDED": (220, 60, 61)}   # status colours


def level_of(rho: float, thresholds=(2.0, 4.0)) -> int:
    return int(rho >= thresholds[0]) + int(rho >= thresholds[1])


@dataclass
class ZoneGrid:
    camera: Camera
    zone_m: float = 3.0
    stride: int = 8
    min_visible: float = 0.5        # a zone counts when at least half of it is visible
    max_distance: float = 60.0      # ignore the plaza beyond this (metres from the camera)

    def __post_init__(self):
        cam, s = self.camera, self.stride
        area = cam.pixel_area(HEAD_HEIGHT)
        h8, w8 = cam.height // s, cam.width // s
        a = area[: h8 * s, : w8 * s].reshape(h8, s, w8, s)
        finite = np.isfinite(a).all(axis=(1, 3))
        self.cell_area = np.where(finite, np.where(np.isfinite(a), a, 0).sum(axis=(1, 3)), 0.0)
        X, Y, valid = cam.plane_coords(HEAD_HEIGHT, 1)
        Xc = X[s // 2::s, s // 2::s][:h8, :w8]
        Yc = Y[s // 2::s, s // 2::s][:h8, :w8]
        ok = finite & valid[s // 2::s, s // 2::s][:h8, :w8] & (Yc < self.max_distance) & (Yc > 0)
        zi = np.floor(Xc / self.zone_m).astype(np.int64)
        zj = np.floor(Yc / self.zone_m).astype(np.int64)
        uniq, inv = np.unique(np.stack([zi[ok], zj[ok]], 1), axis=0, return_inverse=True)
        inv = np.asarray(inv).ravel()
        self.zone_of_cell = np.full(zi.shape, -1, np.int64)
        self.zone_of_cell[ok] = inv
        self.zone_ij = uniq
        n = len(uniq)
        self.zone_area = np.bincount(inv, weights=self.cell_area[ok], minlength=n)
        self.usable = self.zone_area >= self.min_visible * self.zone_m ** 2
        self.n = n

    def zone_density(self, d8: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(people per zone, people per square metre per zone) from a stride-8 density map."""
        ok = self.zone_of_cell >= 0
        cnt = np.bincount(self.zone_of_cell[ok], weights=d8[: ok.shape[0], : ok.shape[1]][ok], minlength=self.n)
        rho = np.where(self.zone_area > 0, cnt / np.maximum(self.zone_area, 1e-6), 0.0)
        return cnt, rho

    def zone_polygon(self, k: int) -> np.ndarray:
        """Image polygon of zone k (on the head plane)."""
        i, j = self.zone_ij[k]
        zm = self.zone_m
        g = np.array([[i * zm, j * zm], [(i + 1) * zm, j * zm], [(i + 1) * zm, (j + 1) * zm], [i * zm, (j + 1) * zm]],
                     np.float64)
        H = self.camera.plane_to_image(HEAD_HEIGHT)
        return cv2.perspectiveTransform(g.reshape(-1, 1, 2), H).reshape(-1, 2)


def _label(out, text, org, scale=0.45, colour=(25, 25, 25), thick=1):
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    x, y = org
    cv2.rectangle(out, (x - 3, y - th - 4), (x + tw + 3, y + base + 1), (255, 255, 255), -1)
    cv2.putText(out, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, colour, thick, cv2.LINE_AA)
    return tw


def overlay(img: np.ndarray, grid: ZoneGrid, d8: np.ndarray, thresholds=(2.0, 4.0), title: str = "",
            alerts: list[str] | None = None, panel: str = "bottom-right") -> np.ndarray:
    """Zones filled with their level's colour (stronger where denser) and labelled with people/m^2, plus a status
    panel (title, people in view, densest zone, level, alerts) and a legend."""
    h, w = img.shape[:2]
    _, rho = grid.zone_density(d8)
    out = img.copy()
    lay = out.astype(np.float32)
    alpha_map = np.zeros((h, w), np.float32)
    col_map = np.zeros((h, w, 3), np.float32)
    for k in range(grid.n):
        if not grid.usable[k] or rho[k] < 0.3:
            continue
        lv = level_of(rho[k], thresholds)
        m = np.zeros((h, w), np.uint8)
        cv2.fillPoly(m, [np.round(grid.zone_polygon(k) * 4).astype(np.int32)], 255, cv2.LINE_AA, shift=2)
        a = (m.astype(np.float32) / 255.0) * float(np.clip(0.12 + rho[k] / 8.0, 0, 0.6))
        alpha_map = np.maximum(alpha_map, a)
        col_map[m > 0] = LEVEL_RGB[LEVEL_NAMES[lv]]
    out = (lay * (1 - alpha_map[..., None]) + col_map * alpha_map[..., None]).astype(np.uint8)
    for k in range(grid.n):
        if not grid.usable[k] or rho[k] < thresholds[0]:
            continue
        lv = level_of(rho[k], thresholds)
        poly = grid.zone_polygon(k)
        cv2.polylines(out, [np.round(poly * 4).astype(np.int32)], True, LEVEL_RGB[LEVEL_NAMES[lv]], 2, cv2.LINE_AA,
                      shift=2)
        c = poly.mean(axis=0)
        if float(np.linalg.norm(poly[1] - poly[0])) > 30 and 0 <= c[0] < w - 30 and 12 <= c[1] < h:
            _label(out, f"{rho[k]:.1f}", (int(c[0]) - 12, int(c[1]) + 5), 0.42)
    usable = grid.usable & (grid.zone_area > 0)
    worst = int(max((level_of(r, thresholds) for r in rho[usable]), default=0))
    peak = float(rho[usable].max()) if usable.any() else 0.0
    lines = ([title] if title else []) + [f"people in view: {d8.sum():.0f}", f"densest zone: {peak:.1f} people/m2",
                                          f"status: {LEVEL_NAMES[worst]}"] + (alerts or [])
    sizes = [cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)[0][0] for t in lines]
    bw, bh = max(sizes) + 16, 21 * len(lines) + 10
    x0 = w - bw - 6 if panel.endswith("right") else 6
    y0 = h - bh - 34 if panel.startswith("bottom") else 6
    box = out[y0:y0 + bh, x0:x0 + bw].astype(np.float32)
    out[y0:y0 + bh, x0:x0 + bw] = (box * 0.25 + 255 * 0.75).astype(np.uint8)
    for i, t in enumerate(lines):
        col, th = (25, 25, 25), 1
        if t.startswith("status"):
            col, th = tuple(int(v * 0.8) for v in LEVEL_RGB[LEVEL_NAMES[worst]]), 2
        elif t.startswith(("RISING", "EARLY")):
            col = (170, 30, 30)
        cv2.putText(out, t, (x0 + 8, y0 + 19 + 21 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, th, cv2.LINE_AA)
    x = 8
    for i, name in enumerate(LEVEL_NAMES):
        lab = f"{name} " + (f"< {thresholds[0]:g}" if i == 0 else f">= {thresholds[i - 1]:g}") + " people/m2"
        (tw, _), _ = cv2.getTextSize(lab, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
        cv2.rectangle(out, (x - 3, h - 26), (x + tw + 25, h - 6), (255, 255, 255), -1)
        cv2.rectangle(out, (x, h - 22), (x + 14, h - 10), LEVEL_RGB[name], -1)
        cv2.putText(out, lab, (x + 19, h - 11), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (25, 25, 25), 1, cv2.LINE_AA)
        x += tw + 36
    return out


@dataclass
class Monitor:
    """Tracks every zone's density over time and raises the alarm on the RATE of increase, not just the level.

    rho is smoothed with an exponential moving average (time constant tau seconds); the trend is the
    least-squares slope over the last `window` seconds (people/m^2 per minute). Alerts:
      RISING          a zone gains more than rate_alarm people/m^2 per minute
      EARLY WARNING   at the current trend a zone will reach OVERCROWDED within `horizon` seconds
    Both only look at zones already holding at least min_density people/m^2: in a nearly empty zone one person
    walking in is a big relative jump but no danger.
    """
    thresholds: tuple = (2.0, 4.0)
    tau: float = 6.0
    window: float = 20.0
    rate_alarm: float = 0.6
    horizon: float = 90.0
    min_density: float = 1.0
    history: deque = field(default_factory=lambda: deque(maxlen=2000))
    ema: np.ndarray | None = None
    last_t: float | None = None

    def update(self, t: float, rho: np.ndarray, usable: np.ndarray) -> dict:
        rho = np.where(usable, rho, 0.0)
        if self.ema is None:
            self.ema = rho.copy()
        else:
            a = 1 - np.exp(-(t - self.last_t) / self.tau)
            self.ema = self.ema + a * (rho - self.ema)
        self.last_t = t
        self.history.append((t, self.ema.copy()))
        ts = np.array([h[0] for h in self.history if h[0] >= t - self.window])
        slope = np.zeros_like(rho)
        if len(ts) >= 4 and ts[-1] - ts[0] > 0.3 * self.window:
            R = np.stack([h[1] for h in self.history if h[0] >= t - self.window])
            tc = ts - ts.mean()
            slope = (tc[:, None] * (R - R.mean(0))).sum(0) / (tc ** 2).sum() * 60.0   # per minute
        slope = np.where(self.ema >= self.min_density, slope, 0.0)
        k = int(np.argmax(self.ema)) if len(self.ema) else 0
        peak = float(self.ema[k]) if len(self.ema) else 0.0
        kr = int(np.argmax(slope)) if len(slope) else 0
        rate = float(slope[kr]) if len(slope) else 0.0
        eta = None
        alerts = []
        if rate > self.rate_alarm:
            alerts.append(f"RISING: +{rate:.1f} people/m2 per minute")
        rising = slope > 0.05
        with np.errstate(divide="ignore", invalid="ignore"):
            tt = np.where(rising & (self.ema < self.thresholds[1]), (self.thresholds[1] - self.ema) / slope * 60.0, np.inf)
        if np.isfinite(tt).any():
            eta = float(np.min(tt))
            if eta < self.horizon and peak < self.thresholds[1]:
                alerts.append(f"EARLY WARNING: overcrowded in ~{eta:.0f} s")
        return {"t": t, "peak": peak, "peak_zone": k, "max_rate": rate, "eta_s": eta, "alerts": alerts,
                "level": level_of(peak, self.thresholds)}
