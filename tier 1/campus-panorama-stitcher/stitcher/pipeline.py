"""High-level orchestration: images in, panorama + metrics out."""

from __future__ import annotations

import logging
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal

import cv2
import numpy as np

from stitcher.blender import apply_gains, blend_feather, blend_multiband, compute_gains, crop_to_valid, warp_all
from stitcher.features import FeatureMethod, detect_features
from stitcher.graph_order import PanoramaLayout, build_layout

logger = logging.getLogger(__name__)

BlendMethod = Literal["feather", "multiband"]
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


@dataclass
class StitchConfig:
    """Tunable parameters for :func:`stitch_images`."""

    features: FeatureMethod = "akaze"
    max_features: int = 4000
    ratio: float = 0.75
    ransac_threshold: float = 4.0
    min_inliers: int = 20
    blend: BlendMethod = "multiband"
    bands: int = 5
    gain_compensation: bool = True
    work_megapixels: float = 0.6  # features are found on a downscaled copy for speed


@dataclass
class PairReport:
    """Measured statistics for one adjacent (spanning-tree) pair."""

    src: str
    dst: str
    matches: int
    inliers: int
    inlier_ratio: float


@dataclass
class StitchResult:
    """Panorama plus everything needed for reporting and diagnostics."""

    panorama: np.ndarray
    layout: PanoramaLayout
    order_names: list[str]
    pair_reports: list[PairReport]
    keypoints_per_image: dict[str, int]
    gains: dict[str, float]
    timings_s: dict[str, float] = field(default_factory=dict)

    def metrics(self, config: StitchConfig) -> dict:
        """JSON-serialisable summary of the run."""
        h, w = self.panorama.shape[:2]
        ratios = [p.inlier_ratio for p in self.pair_reports]
        return {
            "config": asdict(config),
            "detected_order": self.order_names,
            "reference_image": self.order_names[self.layout.order.index(self.layout.reference)],
            "panorama_resolution": {"width": w, "height": h},
            "keypoints_per_image": self.keypoints_per_image,
            "adjacent_pairs": [asdict(p) for p in self.pair_reports],
            "mean_inlier_ratio": float(np.mean(ratios)) if ratios else 0.0,
            "gains": self.gains,
            "timings_s": self.timings_s,
        }


def list_images(inputs: list[Path]) -> list[Path]:
    """Expand directories into sorted image files; keep explicit files as given."""
    paths: list[Path] = []
    for p in inputs:
        if p.is_dir():
            paths += sorted(q for q in p.iterdir() if q.suffix.lower() in IMAGE_EXTENSIONS)
        else:
            paths.append(p)
    return paths


def load_images(paths: list[Path]) -> list[np.ndarray]:
    """Read images as BGR uint8, failing loudly on unreadable files."""
    images = []
    for p in paths:
        img = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(f"Could not read image: {p}")
        images.append(img)
    return images


def working_copy(image: np.ndarray, megapixels: float) -> tuple[np.ndarray, float]:
    """Downscale ``image`` to about ``megapixels`` (never upscale). Returns ``(image, scale)``."""
    if megapixels <= 0:
        return image, 1.0
    mp = image.shape[0] * image.shape[1] / 1e6
    s = min(1.0, float(np.sqrt(megapixels / mp)))
    if s == 1.0:
        return image, 1.0
    return cv2.resize(image, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), s


def _scale_homography(H: np.ndarray, s_src: float, s_dst: float) -> np.ndarray:
    """Lift a homography found on downscaled images back to full resolution."""
    S_src = np.diag([s_src, s_src, 1.0])
    S_dst_inv = np.diag([1.0 / s_dst, 1.0 / s_dst, 1.0])
    H_full = S_dst_inv @ H @ S_src
    return H_full / H_full[2, 2]


def stitch_images(
    images: list[np.ndarray], names: list[str] | None = None, config: StitchConfig | None = None
) -> StitchResult:
    """Stitch N unordered, overlapping images into one panorama.

    Args:
        images: BGR uint8 images in any order.
        names: optional display names (defaults to ``img0``, ``img1`` ...).
        config: pipeline parameters.
    """
    config = config or StitchConfig()
    names = names or [f"img{i}" for i in range(len(images))]
    if len(images) < 2:
        raise ValueError("Need at least two images.")
    timings: dict[str, float] = {}

    t0 = time.perf_counter()
    scaled = [working_copy(img, config.work_megapixels) for img in images]
    small = [im for im, _ in scaled]
    scales = [s for _, s in scaled]
    feats = [detect_features(im, config.features, config.max_features) for im in small]
    for n, f in zip(names, feats):
        logger.info("%s: %d %s keypoints", n, len(f), config.features.upper())
    timings["features"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    sizes = [(im.shape[1], im.shape[0]) for im in small]
    layout = build_layout(feats, sizes, config.ratio, config.ransac_threshold, config.min_inliers)
    timings["matching_and_ordering"] = time.perf_counter() - t0

    # Lift homographies from working resolution to full resolution.
    ref_s = scales[layout.reference]
    full_H = {i: _scale_homography(H, scales[i], ref_s) for i, H in layout.homographies.items()}

    t0 = time.perf_counter()
    warped, _ = warp_all({i: images[i] for i in full_H}, full_H)
    timings["warping"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    gains = np.ones(len(warped))
    if config.gain_compensation and len(warped) > 1:
        gains = compute_gains(warped)
        warped = apply_gains(warped, gains)
        logger.info("Exposure gains: %s", ", ".join(f"{names[w.index]}={g:.3f}" for w, g in zip(warped, gains)))
    if config.blend == "feather":
        pano = blend_feather(warped)
    elif config.blend == "multiband":
        pano = blend_multiband(warped, config.bands)
    else:
        raise ValueError(f"Unknown blend method {config.blend!r}")
    coverage = np.zeros(pano.shape[:2], bool)
    for w in warped:
        coverage |= w.mask > 0
    pano = crop_to_valid(pano, coverage)
    timings["blending"] = time.perf_counter() - t0
    logger.info("Panorama: %d x %d", pano.shape[1], pano.shape[0])

    reports = [
        PairReport(names[m.src], names[m.dst], m.num_matches, m.num_inliers, round(m.inlier_ratio, 4))
        for m in layout.adjacent_pairs
    ]
    return StitchResult(
        panorama=pano,
        layout=layout,
        order_names=[names[i] for i in layout.order],
        pair_reports=reports,
        keypoints_per_image={n: len(f) for n, f in zip(names, feats)},
        gains={names[w.index]: round(float(g), 4) for w, g in zip(warped, gains)},
        timings_s={k: round(v, 3) for k, v in timings.items()},
    )


def downscaled_for_diagnostics(images: list[np.ndarray], config: StitchConfig) -> list[np.ndarray]:
    """Images at the working resolution the matches were found at."""
    return [working_copy(img, config.work_megapixels)[0] for img in images]
