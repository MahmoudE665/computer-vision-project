#!/usr/bin/env python3
"""Command-line entry point for the N-image campus panorama stitcher.

Examples:
    python app.py data/mock --output results/panorama_output.png
    python app.py photos/*.jpg --features orb --blend feather
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import cv2

from stitcher.diagnostics import write_pair_diagnostics
from stitcher.pipeline import StitchConfig, downscaled_for_diagnostics, list_images, load_images, stitch_images

logger = logging.getLogger("stitcher")


def build_parser() -> argparse.ArgumentParser:
    """Create the argparse CLI definition."""
    p = argparse.ArgumentParser(
        prog="campus-panorama-stitcher",
        description="Stitch 2+ overlapping photos (any order) into one panorama.",
    )
    p.add_argument("inputs", nargs="+", type=Path, help="image files and/or directories of images")
    p.add_argument("-o", "--output", type=Path, default=Path("results/panorama_output.png"))
    p.add_argument("--features", choices=["akaze", "orb"], default="akaze", help="feature detector")
    p.add_argument("--max-features", type=int, default=4000, help="keypoint cap per image")
    p.add_argument("--ratio", type=float, default=0.75, help="Lowe ratio-test threshold")
    p.add_argument("--ransac-thresh", type=float, default=4.0, help="RANSAC reprojection error (px)")
    p.add_argument("--min-inliers", type=int, default=20, help="minimum inliers to accept a pair")
    p.add_argument("--blend", choices=["multiband", "feather"], default="multiband")
    p.add_argument("--bands", type=int, default=5, help="pyramid levels for multi-band blending")
    p.add_argument("--no-gain", action="store_true", help="disable exposure gain compensation")
    p.add_argument("--work-mp", type=float, default=0.6, help="megapixels used for feature matching (0 = full)")
    p.add_argument("--diagnostics", type=Path, default=Path("results/inlier_matches.png"),
                   help="stacked inlier diagnostic for all adjacent pairs")
    p.add_argument("--pair-dir", type=Path, default=Path("results/pairs"),
                   help="directory for one diagnostic image per adjacent pair")
    p.add_argument("--metrics", type=Path, default=Path("results/metrics.json"), help="JSON run report")
    p.add_argument("--no-diagnostics", action="store_true", help="skip all diagnostic images")
    p.add_argument("-v", "--verbose", action="store_true", help="debug logging")
    return p


def main(argv: list[str] | None = None) -> int:
    """Run the CLI; returns a process exit code."""
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    paths = list_images(args.inputs)
    if len(paths) < 2:
        logger.error("Found %d image(s); need at least 2.", len(paths))
        return 2
    logger.info("Loading %d images", len(paths))
    images = load_images(paths)
    names = [p.stem for p in paths]

    config = StitchConfig(
        features=args.features,
        max_features=args.max_features,
        ratio=args.ratio,
        ransac_threshold=args.ransac_thresh,
        min_inliers=args.min_inliers,
        blend=args.blend,
        bands=args.bands,
        gain_compensation=not args.no_gain,
        work_megapixels=args.work_mp,
    )
    try:
        result = stitch_images(images, names, config)
    except ValueError as exc:
        logger.error("Stitching failed: %s", exc)
        return 1

    args.output.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(args.output), result.panorama)
    logger.info("Wrote panorama %s", args.output)

    if not args.no_diagnostics:
        small = downscaled_for_diagnostics(images, config)
        written = write_pair_diagnostics(
            dict(enumerate(small)), dict(enumerate(names)), result.layout.adjacent_pairs,
            args.pair_dir, args.diagnostics,
        )
        logger.info("Wrote %d diagnostic image(s)", len(written))

    metrics = result.metrics(config)
    args.metrics.parent.mkdir(parents=True, exist_ok=True)
    args.metrics.write_text(json.dumps(metrics, indent=2))
    for rep in result.pair_reports:
        logger.info("  %s -> %s: inliers %d/%d (%.1f%%)", rep.src, rep.dst, rep.inliers, rep.matches,
                    100 * rep.inlier_ratio)
    logger.info("Order: %s | panorama %dx%d", " -> ".join(result.order_names),
                metrics["panorama_resolution"]["width"], metrics["panorama_resolution"]["height"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
