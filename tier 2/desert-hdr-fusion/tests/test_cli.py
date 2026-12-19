"""End-to-end tests: synthetic bracket -> CLI -> outputs and metrics."""

import json
from pathlib import Path

import numpy as np
from click.testing import CliRunner

import create_synthetic_bracket
from cli import cli


def test_generator_outputs(synthetic_dir: Path) -> None:
    frames = sorted((synthetic_dir / "bracket").glob("exp_*.png"))
    assert len(frames) == 5
    exposures = json.loads((synthetic_dir / "bracket" / "exposures.json").read_text())
    assert list(exposures.values()) == list(create_synthetic_bracket.EXPOSURE_TIMES)
    gt = np.load(synthetic_dir / "ground_truth" / "radiance.npy")
    assert gt.shape == (214, 320, 3)
    assert np.log2(gt.max() / gt.min()) > 15  # genuinely high dynamic range


def _run(args: list[str]) -> dict:
    result = CliRunner().invoke(cli, args, catch_exceptions=False)
    assert result.exit_code == 0, result.output
    return result


def test_fuse_end_to_end(synthetic_dir: Path, tmp_path: Path) -> None:
    gt = synthetic_dir / "ground_truth"
    out = tmp_path / "plain"
    result = _run(["fuse", str(synthetic_dir / "bracket"), "--out", str(out),
                   "--ground-truth", str(gt / "radiance.npy"), "--save-hdr"])
    assert "Clipped pixels" in result.output
    for name in ("fused.png", "hdr_comparison.png", "metrics.json", "fused.hdr"):
        assert (out / name).exists(), name
    metrics = json.loads((out / "metrics.json").read_text())
    assert metrics["clipped"]["middle"]["total"] > 0.2
    assert metrics["clipped_reduction_pct"]["total"] > 90
    assert metrics["dynamic_range_stops"]["hdr"] > metrics["dynamic_range_stops"]["middle_usable"]
    assert metrics["ground_truth"]["log2_rmse_all"] < 0.3


def test_deghost_reduces_motion_error(synthetic_dir: Path, tmp_path: Path) -> None:
    gt = synthetic_dir / "ground_truth"
    out = tmp_path / "deghost"
    grid = tmp_path / "figs" / "grid.png"
    _run(["fuse", str(synthetic_dir / "bracket"), "--out", str(out), "--deghost", "--tonemap", "drago",
          "--grid", str(grid), "--ground-truth", str(gt / "radiance.npy"),
          "--motion-mask", str(gt / "motion_mask.png")])
    assert grid.exists() and (out / "deghost_comparison.png").exists() and (out / "ghost_mask.png").exists()
    ev = json.loads((out / "metrics.json").read_text())["ground_truth"]
    assert ev["log2_rmse_motion"] < 0.6 * ev["log2_rmse_motion_without_deghost"]


def test_explicit_times_and_bad_input(synthetic_dir: Path, tmp_path: Path) -> None:
    frames = sorted(str(p) for p in (synthetic_dir / "bracket").glob("exp_*.png"))
    times = ",".join(f"{t:.10f}" for t in create_synthetic_bracket.EXPOSURE_TIMES)
    _run(["fuse", *frames, "--times", times, "--out", str(tmp_path / "t"), "--global", "--gamma", "2.2"])
    bad = CliRunner().invoke(cli, ["fuse", *frames, "--times", "1/100,1/10", "--out", str(tmp_path / "x")])
    assert bad.exit_code != 0 and "exposure times" in bad.output
