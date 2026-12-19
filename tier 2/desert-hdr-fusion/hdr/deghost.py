"""Ghost detection for brackets with slight subject motion.

Anything that moves between exposures (wind-blown tumbleweed, a walking camel,
heat-shimmering foliage) is merged from several positions at once and shows up
as a semi-transparent "ghost". We detect it by comparing every frame against a
reference *in radiance space*, where differently exposed frames should agree:

1. Each frame gives a radiance estimate ``log2(f^-1(Z_i) / t_i)`` of luminance,
   valid only where the frame is neither saturated nor in the noise floor.
2. The reference is the middle exposure where it is valid. Where it is clipped
   (e.g. blown-out sand) its value is still a one-sided **bound**: the true
   radiance is at least as bright as the saturated reading (or at most as
   bright as a crushed one), so a darker estimate from another frame must be a
   moving object. Those pixels are also checked against the per-pixel
   **median** of all valid estimates.
3. Pixels that disagree with the reference by more than ``threshold`` stops are
   flagged, then cleaned with a morphological opening and grown by dilation to
   swallow soft edges. The reference frame itself is never masked, so the moving
   object appears exactly once, where it was in the reference.
"""

from __future__ import annotations

import warnings
from typing import Sequence

import cv2
import numpy as np
from numpy.typing import NDArray

from hdr.radiance import BoolArray, Gamma, linearize, luminance, to_unit


def radiance_log2(image: NDArray, exposure_time: float, gamma: Gamma = 2.2, blur: int = 5) -> NDArray[np.float32]:
    """Log2 luminance radiance estimate of one frame, lightly blurred against noise."""
    lum = luminance(linearize(image, gamma)) / np.float32(exposure_time)
    log_lum = np.log2(np.maximum(lum, 1e-9)).astype(np.float32)
    if blur > 1:
        log_lum = cv2.GaussianBlur(log_lum, (blur, blur), 0)
    return log_lum


def valid_mask(image: NDArray, low: float = 0.06, high: float = 0.95) -> BoolArray:
    """Pixels whose brightest channel is inside the trustworthy range."""
    zmax = to_unit(image).max(axis=2)
    return (zmax > low) & (zmax < high)


def detect_ghosts(
    images: Sequence[NDArray],
    exposure_times: Sequence[float],
    gamma: Gamma = 2.2,
    reference: int | None = None,
    threshold: float = 0.6,
    low: float = 0.06,
    high: float = 0.95,
    merge_low: float = 0.02,
    open_px: int = 3,
    dilate_px: int = 9,
) -> NDArray[np.bool_]:
    """Detect moving-object pixels in each frame of a bracket.

    Args:
        images: Display-encoded RGB frames sorted by exposure time.
        exposure_times: Exposure time in seconds per frame.
        gamma: Gamma used for linearisation.
        reference: Index of the reference frame (default: middle exposure).
        threshold: Radiance disagreement, in stops, above which a pixel is a ghost.
        low: Encoded value below which a pixel is considered noise.
        high: Encoded value above which a pixel is considered saturated.
        merge_low: Noise-floor level used by the merge. The clipped-reference bound test
            check every pixel the merge could use, down to this level, because
            where the reference is clipped even a faint, noisy reading of the
            moving object would otherwise be the only sample left.
        open_px: Kernel size of the morphological opening (removes speckle).
        dilate_px: Kernel size of the final dilation (covers soft edges).

    Returns:
        Boolean array of shape ``(N, H, W)``; ``True`` marks pixels to exclude
        from the merge for that frame. The reference frame's mask is all False.
    """
    n = len(images)
    if n != len(exposure_times):
        raise ValueError("one exposure time per image is required")
    ref = n // 2 if reference is None else reference
    if not 0 <= ref < n:
        raise ValueError(f"reference index {ref} out of range")

    logs = np.stack([radiance_log2(img, t, gamma) for img, t in zip(images, exposure_times)])
    valid = np.stack([valid_mask(img, low, high) for img in images])
    # Erode validity a little so blurred values near clipped edges are not trusted.
    erode_kernel = np.ones((3, 3), np.uint8)
    valid = np.stack([cv2.erode(v.astype(np.uint8), erode_kernel).astype(bool) for v in valid])
    usable = np.stack([valid_mask(img, merge_low, high) for img in images])

    with warnings.catch_warnings():  # all-NaN columns are expected where every frame clips
        warnings.simplefilter("ignore", RuntimeWarning)
        median = np.nanmedian(np.where(valid, logs, np.nan), axis=0) if valid.any() else None
    reference_log = np.where(valid[ref], logs[ref], np.nan if median is None else median)
    has_reference = np.isfinite(reference_log)
    ref_z = to_unit(images[ref]).max(axis=2)
    ref_saturated = ref_z >= high
    ref_dark = ref_z <= low
    # Brightest radiance a crushed reference pixel can hide: the noise-floor level.
    dark_bound = float(np.log2(linearize(np.float32(low), gamma) / exposure_times[ref]))

    open_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_px, open_px))
    dilate_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate_px, dilate_px))
    masks = np.zeros((n,) + images[0].shape[:2], dtype=bool)
    for i in range(n):
        if i == ref:
            continue
        diff = np.abs(logs[i] - np.nan_to_num(reference_log))
        ghost = (diff > threshold) & has_reference & valid[i]
        # Darker than a clipped reference reading: checked down to the merge's noise floor.
        ghost |= ref_saturated & (logs[i] < logs[ref] - threshold) & usable[i]
        # Brighter than anything a crushed reference could hide: only trusted (non-noise) frames.
        ghost |= ref_dark & (logs[i] > dark_bound + threshold) & valid[i]
        ghost_u8 = ghost.astype(np.uint8)
        if open_px > 1:
            ghost_u8 = cv2.morphologyEx(ghost_u8, cv2.MORPH_OPEN, open_kernel)
        if dilate_px > 1:
            ghost_u8 = cv2.dilate(ghost_u8, dilate_kernel)
        masks[i] = ghost_u8.astype(bool)
    return masks
