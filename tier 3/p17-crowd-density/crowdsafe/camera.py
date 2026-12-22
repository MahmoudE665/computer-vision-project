"""An elevated pinhole camera over a flat plaza: projection, the homography to any horizontal plane, and the
ground area each pixel covers (what turns 'people per pixel' into 'people per square metre').

World frame: X to the right, Y forward (away from the camera), Z up; the ground is Z = 0 and the camera stands
at (0, 0, height_m), looking forward and tilted down by pitch_deg.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

HEAD_HEIGHT = 1.60      # m, the plane where heads are (crowd analysis maps heads, not feet)
HEAD_RADIUS = 0.11      # m


@dataclass
class Camera:
    width: int
    height: int
    f: float                # focal length in pixels
    height_m: float         # camera height above the ground
    pitch_deg: float        # tilt below the horizon
    cx: float | None = None
    cy: float | None = None

    def __post_init__(self):
        if self.cx is None:
            self.cx = self.width / 2.0
        if self.cy is None:
            self.cy = self.height / 2.0

    # --------------------------------------------------------------------------------------------- geometry
    @property
    def R(self) -> np.ndarray:
        t = np.radians(self.pitch_deg)
        right = [1.0, 0.0, 0.0]
        down = [0.0, -np.sin(t), -np.cos(t)]
        fwd = [0.0, np.cos(t), -np.sin(t)]
        return np.array([right, down, fwd])

    @property
    def C(self) -> np.ndarray:
        return np.array([0.0, 0.0, self.height_m])

    @property
    def K(self) -> np.ndarray:
        return np.array([[self.f, 0, self.cx], [0, self.f, self.cy], [0, 0, 1.0]])

    def project(self, P: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """World points (N x 3) -> pixel coordinates (N x 2) and depth along the optical axis (N,)."""
        Pc = (np.asarray(P, np.float64) - self.C) @ self.R.T
        z = Pc[:, 2]
        uv = np.stack([self.cx + self.f * Pc[:, 0] / z, self.cy + self.f * Pc[:, 1] / z], axis=1)
        return uv, z

    def plane_to_image(self, z: float = 0.0) -> np.ndarray:
        """3x3 homography from (X, Y) on the horizontal plane Z = z to pixels."""
        R = self.R
        t = -R @ (self.C - np.array([0.0, 0.0, z]))
        H = self.K @ np.column_stack([R[:, 0], R[:, 1], t])
        return H / H[2, 2]

    def image_to_plane(self, z: float = 0.0) -> np.ndarray:
        H = np.linalg.inv(self.plane_to_image(z))
        return H / H[2, 2]

    def horizon_v(self) -> float:
        """Image row of the horizon (rows above it never meet the ground)."""
        return self.cy - self.f * np.tan(np.radians(self.pitch_deg))

    # ------------------------------------------------------------------------------------------ dense maps
    def plane_coords(self, z: float = HEAD_HEIGHT, step: int = 1) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(X, Y) on plane Z = z for every pixel centre (subsampled by step), and a mask of valid pixels
        (below the horizon and in front of the camera)."""
        vs, us = np.mgrid[0:self.height:step, 0:self.width:step].astype(np.float64) + 0.5
        Hm = self.image_to_plane(z)
        den = Hm[2, 0] * us + Hm[2, 1] * vs + Hm[2, 2]
        X = (Hm[0, 0] * us + Hm[0, 1] * vs + Hm[0, 2]) / den
        Y = (Hm[1, 0] * us + Hm[1, 1] * vs + Hm[1, 2]) / den
        valid = (vs > self.horizon_v() + 2) & (Y > 0) & (den > 0) if z < self.height_m else np.zeros_like(us, bool)
        return X, Y, valid

    def pixel_area(self, z: float = HEAD_HEIGHT, step: int = 1) -> np.ndarray:
        """Square metres of the plane Z = z seen by each pixel (|det| of the image->plane Jacobian).
        Inf above the horizon."""
        vs, us = np.mgrid[0:self.height:step, 0:self.width:step].astype(np.float64) + 0.5
        Hm = self.image_to_plane(z)
        w = Hm[2, 0] * us + Hm[2, 1] * vs + Hm[2, 2]
        # for a homography the Jacobian determinant is det(H) / w^3
        area = np.abs(np.linalg.det(Hm) / w ** 3)
        _, Y, valid = self.plane_coords(z, step)
        area[~valid] = np.inf
        return area

    def head_radius_px(self, step: int = 1) -> np.ndarray:
        """Expected head radius in pixels at every pixel, assuming a head there at HEAD_HEIGHT."""
        X, Y, valid = self.plane_coords(HEAD_HEIGHT, step)
        P = np.stack([X.ravel(), Y.ravel(), np.full(X.size, HEAD_HEIGHT)], axis=1)
        _, z = self.project(P)
        r = (self.f * HEAD_RADIUS / np.maximum(z, 1e-3)).reshape(X.shape)
        r[~valid] = 0.0
        return r

    # ---------------------------------------------------------------------------------------------- io
    def to_dict(self) -> dict:
        return {k: float(v) if isinstance(v, (float, np.floating)) else v for k, v in asdict(self).items()}

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=1))

    @classmethod
    def load(cls, path: str | Path) -> "Camera":
        return cls(**json.loads(Path(path).read_text()))

    @classmethod
    def from_fov(cls, width: int, height: int, hfov_deg: float, height_m: float, pitch_deg: float) -> "Camera":
        f = (width / 2.0) / np.tan(np.radians(hfov_deg) / 2.0)
        return cls(width, height, float(f), float(height_m), float(pitch_deg))
