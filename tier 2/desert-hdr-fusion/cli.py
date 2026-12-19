"""Command-line interface for desert-hdr-fusion.

Examples:
    python cli.py fuse data/synthetic/bracket --out results
    python cli.py fuse shots/*.jpg --times 1/2000,1/500,1/125 --tonemap drago --deghost
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Sequence

import click
import cv2
import numpy as np
from numpy.typing import NDArray

from hdr import io as hdr_io
from hdr.deghost import detect_ghosts
from hdr.metrics import (
    clip_masks,
    clipped_fraction,
    erode_mask,
    dynamic_range_stops,
    fraction_within,
    local_contrast,
    log2_rmse,
    reduction_pct,
    tonal_levels,
)
from hdr.radiance import Gamma, linearize, merge_radiance
from hdr.tonemap import tonemap
from hdr.visualize import comparison_grid, deghost_comparison


def _parse_gamma(value: str) -> Gamma:
    if value.lower() == "srgb":
        return "srgb"
    try:
        g = float(value)
    except ValueError as exc:
        raise click.BadParameter("gamma must be a number or 'srgb'") from exc
    if g <= 0:
        raise click.BadParameter("gamma must be positive")
    return g


def align_mtb(images: Sequence[NDArray[np.uint8]]) -> list[NDArray[np.uint8]]:
    """Translate frames onto each other with Ward's median-threshold bitmaps."""
    bgr = [cv2.cvtColor(im, cv2.COLOR_RGB2BGR) for im in images]
    aligned: list[NDArray[np.uint8]] = [im.copy() for im in bgr]
    cv2.createAlignMTB().process(bgr, aligned)
    return [cv2.cvtColor(im, cv2.COLOR_BGR2RGB) for im in aligned]


@click.group()
@click.version_option(version="1.0.0", prog_name="desert-hdr-fusion")
def cli() -> None:
    """Multi-exposure HDR fusion for harsh desert lighting."""


@cli.command()
@click.argument("inputs", nargs=-1, required=True, type=click.Path(exists=True, path_type=Path))
@click.option("--times", default=None, help="Comma-separated exposure times, e.g. '1/1000,1/250,1/60'.")
@click.option("--out", "out_dir", default=Path("results"), type=click.Path(path_type=Path), show_default=True,
              help="Directory for fused image, metrics and figures.")
@click.option("--grid", "grid_path", default=None, type=click.Path(path_type=Path),
              help="Where to save the comparison grid [default: OUT/hdr_comparison.png].")
@click.option("--tonemap", "method", type=click.Choice(["reinhard", "drago"]), default="reinhard", show_default=True)
@click.option("--local/--global", "local", default=True, show_default=True,
              help="Compress large-scale range with an edge-preserving base layer before the global curve.")
@click.option("--base-stops", default=7.0, show_default=True, help="Base-layer range in stops for --local.")
@click.option("--key", default=0.25, show_default=True, help="Reinhard key value (overall brightness).")
@click.option("--bias", default=0.85, show_default=True, help="Drago bias (lower = brighter shadows).")
@click.option("--gamma", "gamma_str", default="2.2", show_default=True, help="Input gamma, a number or 'srgb'.")
@click.option("--weight", type=click.Choice(["hat", "gaussian"]), default="hat", show_default=True)
@click.option("--deghost", is_flag=True, help="Detect moving objects and mask their ghosts.")
@click.option("--ghost-threshold", default=0.6, show_default=True, help="Ghost threshold in stops.")
@click.option("--align", is_flag=True, help="Align hand-held frames (MTB) before merging.")
@click.option("--save-hdr", is_flag=True, help="Also write the radiance map as fused.hdr.")
@click.option("--ground-truth", type=click.Path(exists=True, path_type=Path), default=None,
              help="Optional .npy radiance map to score the merge against (synthetic data).")
@click.option("--motion-mask", type=click.Path(exists=True, path_type=Path), default=None,
              help="Optional PNG mask of moving pixels, used with --ground-truth.")
def fuse(
    inputs: tuple[Path, ...],
    times: str | None,
    out_dir: Path,
    grid_path: Path | None,
    method: str,
    local: bool,
    base_stops: float,
    key: float,
    bias: float,
    gamma_str: str,
    weight: str,
    deghost: bool,
    ghost_threshold: float,
    align: bool,
    save_hdr: bool,
    ground_truth: Path | None,
    motion_mask: Path | None,
) -> None:
    """Fuse a 3-5 frame exposure bracket into a tone-mapped 8-bit image.

    INPUTS are image files or a directory of frames.
    """
    gamma = _parse_gamma(gamma_str)
    timings: dict[str, float] = {}
    start = time.perf_counter()

    try:
        images, exposure_times, paths = hdr_io.load_bracket(
            list(inputs), hdr_io.parse_times(times) if times else None
        )
    except ValueError as exc:
        raise click.UsageError(str(exc)) from exc
    timings["load_s"] = time.perf_counter() - start

    if align:
        t0 = time.perf_counter()
        images = align_mtb(images)
        timings["align_s"] = time.perf_counter() - t0

    ref = len(images) // 2
    masks = None
    if deghost:
        t0 = time.perf_counter()
        masks = detect_ghosts(images, exposure_times, gamma=gamma, reference=ref, threshold=ghost_threshold)
        timings["deghost_s"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    hdr = merge_radiance(images, exposure_times, gamma=gamma, weight=weight, masks=masks)
    timings["merge_s"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    tm_kwargs = {"key": key} if method == "reinhard" else {"bias": bias}
    tm_kwargs.update(local=local, base_stops=base_stops)
    fused = tonemap(hdr, method, gamma=gamma, **tm_kwargs)
    timings["tonemap_s"] = time.perf_counter() - t0
    timings["pipeline_s"] = time.perf_counter() - start
    h, w = images[0].shape[:2]
    timings["megapixels"] = h * w / 1e6

    middle = images[ref]
    clip_mid, clip_fused = clipped_fraction(middle), clipped_fraction(fused)
    hi_mask, lo_mask = clip_masks(middle)
    # Detail regions: blown highlights, and deep shadows (local mean <= 10/255, i.e. visually black).
    hi_core = erode_mask(hi_mask)
    lo_core = erode_mask(cv2.blur(middle.max(axis=2), (7, 7)) <= 10)
    middle_radiance = linearize(middle, gamma) / np.float32(exposure_times[ref])
    metrics: dict = {
        "frames": [p.name for p in paths],
        "exposure_times_s": exposure_times,
        "resolution": [w, h],
        "tonemap": method + (" + local base compression" if local else ""),
        "deghost": deghost,
        "clipped": {"middle": clip_mid.as_dict(), "fused": clip_fused.as_dict()},
        "clipped_reduction_pct": {
            "highlight": reduction_pct(clip_mid.highlight, clip_fused.highlight),
            "shadow": reduction_pct(clip_mid.shadow, clip_fused.shadow),
            "total": reduction_pct(clip_mid.total, clip_fused.total),
        },
        "dynamic_range_stops": {
            "middle_usable": dynamic_range_stops(middle_radiance, ~(hi_mask | lo_mask)),
            "hdr": dynamic_range_stops(hdr),
        },
        "tonal_levels_in_clipped_regions": {
            "highlight_region": {"middle": tonal_levels(middle, hi_core), "fused": tonal_levels(fused, hi_core)},
            "shadow_region": {"middle": tonal_levels(middle, lo_core), "fused": tonal_levels(fused, lo_core)},
        },
        "detail_mean_abs_laplacian": {
            "highlight_region": {"middle": local_contrast(middle, hi_core), "fused": local_contrast(fused, hi_core)},
            "shadow_region": {"middle": local_contrast(middle, lo_core), "fused": local_contrast(fused, lo_core)},
        },
        "timings": timings,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    hdr_io.save_rgb(out_dir / "fused.png", fused)
    if save_hdr:
        hdr_io.save_hdr(out_dir / "fused.hdr", hdr)

    plain_hdr = None
    if masks is not None:
        plain_hdr = merge_radiance(images, exposure_times, gamma=gamma, weight=weight)
        plain = tonemap(plain_hdr, method, gamma=gamma, **tm_kwargs)
        union = masks.any(axis=0)
        metrics["ghost_mask_pct"] = 100.0 * float(union.mean())
        hdr_io.save_rgb(out_dir / "deghost_comparison.png", deghost_comparison(plain, fused, union))
        hdr_io.save_rgb(out_dir / "ghost_mask.png", np.repeat((union * 255).astype(np.uint8)[..., None], 3, axis=2))

    if ground_truth is not None:
        gt = np.load(ground_truth).astype(np.float32)
        if gt.shape != hdr.shape:
            raise click.UsageError(f"ground truth shape {gt.shape} != {hdr.shape}")
        region = None
        if motion_mask is not None:
            region = cv2.imread(str(motion_mask), cv2.IMREAD_GRAYSCALE) > 127
        eval_block = {
            "log2_rmse_all": log2_rmse(hdr, gt),
            "within_half_stop_pct_middle": 100.0 * fraction_within(middle_radiance, gt),
            "within_half_stop_pct_hdr": 100.0 * fraction_within(hdr, gt),
            "highlights_within_half_stop_pct_middle": 100.0 * fraction_within(middle_radiance, gt, mask=hi_core),
            "highlights_within_half_stop_pct_hdr": 100.0 * fraction_within(hdr, gt, mask=hi_core),
            "shadows_within_half_stop_pct_middle": 100.0 * fraction_within(middle_radiance, gt, mask=lo_core),
            "shadows_within_half_stop_pct_hdr": 100.0 * fraction_within(hdr, gt, mask=lo_core),
        }
        if region is not None:
            eval_block["log2_rmse_motion"] = log2_rmse(hdr, gt, region)
        if plain_hdr is not None:
            eval_block["log2_rmse_all_without_deghost"] = log2_rmse(plain_hdr, gt)
            if region is not None:
                eval_block["log2_rmse_motion_without_deghost"] = log2_rmse(plain_hdr, gt, region)
        metrics["ground_truth"] = eval_block

    stats_line = (
        f"{len(images)} frames, {w}x{h}, {method} tone map"
        f"{', deghost' if deghost else ''} | clipped pixels {100 * clip_mid.total:.1f}% -> "
        f"{100 * clip_fused.total:.2f}% ({metrics['clipped_reduction_pct']['total']:.1f}% reduction) | "
        f"pipeline {timings['pipeline_s']:.2f} s"
    )
    grid = comparison_grid(
        images, exposure_times, fused, reference=ref,
        title="Desert HDR fusion: 5-frame bracket vs. single middle exposure" if len(images) == 5
        else "Desert HDR fusion vs. single middle exposure",
        stats_line=stats_line,
        reference_clip_label=f"{100 * clip_mid.highlight:.1f}% blown, {100 * clip_mid.shadow:.1f}% crushed",
        fused_clip_label=f"{100 * clip_fused.highlight:.2f}% blown, {100 * clip_fused.shadow:.2f}% crushed",
    )
    grid_path = grid_path or out_dir / "hdr_comparison.png"
    hdr_io.save_rgb(grid_path, grid)
    metrics["timings"]["total_with_figures_s"] = time.perf_counter() - start
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))

    click.echo(f"Fused {len(images)} frames ({w}x{h}) in {timings['pipeline_s']:.2f} s")
    click.echo(
        f"Clipped pixels: middle {100 * clip_mid.total:.2f}% "
        f"(hi {100 * clip_mid.highlight:.2f}%, lo {100 * clip_mid.shadow:.2f}%) -> fused "
        f"{100 * clip_fused.total:.3f}%  [{metrics['clipped_reduction_pct']['total']:.1f}% reduction]"
    )
    dr = metrics["dynamic_range_stops"]
    click.echo(f"Dynamic range: middle (unclipped) {dr['middle_usable']:.1f} stops -> HDR {dr['hdr']:.1f} stops")
    if "ghost_mask_pct" in metrics:
        click.echo(f"Ghost mask covers {metrics['ghost_mask_pct']:.2f}% of pixels")
    if "ground_truth" in metrics:
        click.echo("Ground truth: " + ", ".join(f"{k}={v:.3f}" for k, v in metrics["ground_truth"].items()))
    levels = metrics["tonal_levels_in_clipped_regions"]
    detail = metrics["detail_mean_abs_laplacian"]
    click.echo(
        "Tonal levels in clipped regions: highlights "
        f"{levels['highlight_region']['middle']} -> {levels['highlight_region']['fused']}, shadows "
        f"{levels['shadow_region']['middle']} -> {levels['shadow_region']['fused']}; "
        f"highlight detail |Laplacian| {detail['highlight_region']['middle']:.2f} -> "
        f"{detail['highlight_region']['fused']:.2f}"
    )
    click.echo(f"Wrote {out_dir / 'fused.png'}, {grid_path}, {out_dir / 'metrics.json'}")


if __name__ == "__main__":
    cli()
