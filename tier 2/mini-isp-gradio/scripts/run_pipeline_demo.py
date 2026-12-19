"""Run the ISP on the bundled sample, save visual results and measure quality + speed.

Outputs (in ``results/``):

* ``isp_stages.png``  -- raw Bayer -> demosaiced -> white balanced -> CCM -> gamma strip
* ``comparison.png``  -- ISP output | reference JPEG | amplified absolute error
* ``metrics.json``    -- PSNR / SSIM per configuration and median stage runtimes

Usage::

    python scripts/generate_sample_bayer.py   # once, if samples/ is empty
    python scripts/run_pipeline_demo.py
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from isp.metrics import abs_diff_heatmap, psnr, ssim
from isp.pipeline import STAGE_LABELS, ISPParams, run_pipeline, stage_preview
from isp.raw_io import load_raw
from isp.viz import make_stage_strip

CONFIGS: dict[str, dict[str, object]] = {
    "bilinear, WB after demosaic": {"demosaic_method": "bilinear", "wb_in_cfa": False},
    "malvar, WB after demosaic (default)": {"demosaic_method": "malvar", "wb_in_cfa": False},
    "bilinear, WB on mosaic": {"demosaic_method": "bilinear", "wb_in_cfa": True},
    "malvar, WB on mosaic": {"demosaic_method": "malvar", "wb_in_cfa": True},
}


def params_from_meta(meta: dict, **overrides: object) -> ISPParams:
    """Build :class:`ISPParams` from a sample's metadata sidecar."""
    p = ISPParams(
        black_level=float(meta["black_level"]),
        white_level=float(meta["white_level"]),
        pattern=str(meta["pattern"]),
        wb_gains=tuple(float(g) for g in meta["wb_gains"]),  # type: ignore[arg-type]
    )
    if "ccm" in meta:
        p.ccm = np.asarray(meta["ccm"], dtype=np.float32)
    for k, v in overrides.items():
        setattr(p, k, v)
    return p


def time_stages(raw: np.ndarray, params: ISPParams, repeats: int) -> dict[str, float]:
    """Median runtime per stage (ms) over ``repeats`` runs after one warm-up."""
    run_pipeline(raw, params)
    runs = [run_pipeline(raw, params).timings_ms for _ in range(repeats)]
    out = {k: statistics.median(r[k] for r in runs) for k in runs[0]}
    out["total"] = statistics.median(sum(r.values()) for r in runs)
    return {k: round(v, 2) for k, v in out.items()}


def main(argv: list[str] | None = None) -> dict:
    """CLI entry point. Returns the metrics dict that is also written to JSON."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--samples", type=Path, default=ROOT / "samples")
    ap.add_argument("--out", type=Path, default=ROOT / "results")
    ap.add_argument("--sample", default="chart_daylight", help="sample used for the figures")
    ap.add_argument("--repeats", type=int, default=20)
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)

    metrics: dict = {
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "machine": platform.machine(),
            "processor_count": __import__("os").cpu_count(),
        },
        "quality": {},
    }

    for name in ("chart_daylight", "chart_tungsten"):
        raw_path = args.samples / f"{name}_bayer.npy"
        if not raw_path.exists():
            sys.exit(f"{raw_path} not found - run scripts/generate_sample_bayer.py first")
        raw, meta = load_raw(raw_path)
        ref = np.asarray(Image.open(args.samples / f"{name}_reference.jpg").convert("RGB"))
        metrics["quality"][name] = {}
        for label, overrides in CONFIGS.items():
            res = run_pipeline(raw, params_from_meta(meta, **overrides))
            metrics["quality"][name][label] = {
                "psnr_db": round(psnr(res.output, ref), 2),
                "ssim": round(ssim(res.output, ref), 4),
            }

        if name == args.sample:
            params = params_from_meta(meta)
            res = run_pipeline(raw, params)
            metrics["resolution"] = f"{raw.shape[1]}x{raw.shape[0]}"
            metrics["timing_ms_median"] = time_stages(raw, params, args.repeats)
            metrics["timing_repeats"] = args.repeats

            panels = [stage_preview(res, k, params.pattern) for k in STAGE_LABELS]
            labels = [
                "Raw Bayer (CFA, linear)",
                "Demosaiced (linear)",
                "White balanced (linear)",
                "Colour matrix (linear)",
                "Gamma corrected (sRGB)",
            ]
            strip = make_stage_strip(
                panels, labels, title=f"mini-isp stages - {name} ({metrics['resolution']}, Malvar demosaic)"
            )
            Image.fromarray(strip).save(args.out / "isp_stages.png")

            q = metrics["quality"][name]["malvar, WB after demosaic (default)"]
            cmp = make_stage_strip(
                [res.output, ref, abs_diff_heatmap(res.output, ref, gain=4.0)],
                ["mini-isp output", "Reference JPEG", f"|error| x4  (PSNR {q['psnr_db']} dB, SSIM {q['ssim']})"],
                panel_width=480,
                arrows=False,
            )
            Image.fromarray(cmp).save(args.out / "comparison.png")

    (args.out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))
    return metrics


if __name__ == "__main__":
    main()
