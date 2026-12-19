"""Unit and end-to-end tests for the scanner package and CLI."""

from __future__ import annotations

import re
from pathlib import Path

import cv2
import numpy as np
import pytest
from typer.testing import CliRunner

from scanner import (
    DetectionMethod,
    DocumentScanner,
    EnhanceMode,
    Enhancer,
    PdfExporter,
    PerspectiveWarper,
    TextOrienter,
    order_corners,
)
from scanner.geometry import line_intersection, line_through


# ------------------------------------------------------------------ geometry
@pytest.mark.parametrize("shift", range(4))
def test_order_corners_is_permutation_invariant(shift: int) -> None:
    quad = np.array([[10, 12], [200, 5], [210, 300], [5, 290]], dtype=np.float32)
    shuffled = np.roll(quad, shift, axis=0)[::-1]
    np.testing.assert_allclose(order_corners(shuffled), quad)


def test_order_corners_handles_45_degree_rotation() -> None:
    diamond = np.array([[100, 0], [200, 100], [100, 200], [0, 100]], dtype=np.float32)
    ordered = order_corners(diamond)
    # Clockwise winding: positive signed area in image coordinates (y down).
    x, y = ordered[:, 0], ordered[:, 1]
    assert 0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y) > 0


def test_line_intersection_and_line_through_roundtrip() -> None:
    a = line_through(np.array([0.0, 0.0]), np.array([10.0, 10.0]))
    b = line_through(np.array([0.0, 10.0]), np.array([10.0, 0.0]))
    x, y = line_intersection(a, b)  # type: ignore[misc]
    assert x == pytest.approx(5.0, abs=1e-6) and y == pytest.approx(5.0, abs=1e-6)
    assert line_intersection((5.0, 0.0), (9.0, 0.0)) is None  # parallel


def test_warper_snaps_to_a4_and_rectifies() -> None:
    page = np.full((1414, 1000, 3), 255, np.uint8)
    cv2.rectangle(page, (100, 100), (900, 300), (0, 0, 0), -1)
    # Rotated, mildly foreshortened placement, as a hand-held phone would see it.
    quad = np.array([[300, 100], [900, 140], [840, 990], [240, 950]], dtype=np.float32)
    src = np.array([[0, 0], [999, 0], [999, 1413], [0, 1413]], dtype=np.float32)
    photo = cv2.warpPerspective(page, cv2.getPerspectiveTransform(src, quad), (1400, 1500))
    out = PerspectiveWarper(snap_aspect=True).warp(photo, quad)
    h, w = out.shape[:2]
    assert h / w == pytest.approx(np.sqrt(2), rel=0.03)
    # The black bar should land in the top ~25% of the rectified page.
    dark_rows = np.where(out.mean(axis=(1, 2)) < 128)[0]
    assert dark_rows.size and dark_rows.max() < 0.25 * h


# ----------------------------------------------------------------- detection
def test_corner_accuracy_on_synthetic_photos(mock_dataset: tuple[Path, dict[str, dict]]) -> None:
    folder, truth = mock_dataset
    scanner = DocumentScanner()
    ok = 0
    for name, info in truth.items():
        result = scanner.scan_file(folder / name)
        gt = order_corners(np.array(info["corners"], dtype=np.float32))
        diag = np.hypot(*result.original.shape[:2])
        if np.linalg.norm(result.corners - gt, axis=1).max() / diag <= 0.02:
            ok += 1
    assert ok / len(truth) >= 0.85, f"only {ok}/{len(truth)} photos within 2% of diagonal"


def test_blank_image_falls_back_without_crashing() -> None:
    blank = np.full((480, 640, 3), 128, np.uint8)
    result = DocumentScanner().scan(blank)
    assert result.method is DetectionMethod.FULL_FRAME
    assert result.enhanced.size > 0


# --------------------------------------------------------------- enhancement
def test_bw_enhancement_removes_lighting_gradient() -> None:
    h, w = 800, 600
    page = np.full((h, w), 240, np.uint8)
    for y in range(80, 720, 40):
        cv2.putText(page, "lorem ipsum dolor", (40, y), cv2.FONT_HERSHEY_SIMPLEX, 1.0, 30, 2)
    gradient = np.linspace(0.35, 1.0, w, dtype=np.float32)[None, :]
    shaded = (page.astype(np.float32) * gradient).astype(np.uint8)
    out = Enhancer(EnhanceMode.BW).enhance(cv2.cvtColor(shaded, cv2.COLOR_GRAY2BGR))
    assert set(np.unique(out)) <= {0, 255}
    # A naive global threshold would turn the dark left third black; we must not.
    assert (out[:, : w // 3] == 255).mean() > 0.8
    assert (out == 0).mean() > 0.02  # the text survived


def test_color_mode_keeps_three_channels() -> None:
    page = np.full((300, 400, 3), (200, 220, 240), np.uint8)
    assert Enhancer(EnhanceMode.COLOR).enhance(page).shape == (300, 400, 3)


# --------------------------------------------------------------- orientation
def _text_page() -> np.ndarray:
    page = np.full((900, 640, 3), 245, np.uint8)
    for y in range(80, 860, 36):
        cv2.putText(page, "the quick brown fox jumps", (30, y), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (20, 20, 20), 2)
    return page


def test_orienter_turns_sideways_text_and_leaves_upright_text() -> None:
    orienter = TextOrienter()
    upright = _text_page()
    assert orienter.detect(upright) == 0
    sideways = cv2.rotate(upright, cv2.ROTATE_90_COUNTERCLOCKWISE)
    assert orienter.detect(sideways) == 90
    np.testing.assert_array_equal(TextOrienter.rotate(sideways, 90), upright)


def test_manual_rotation_is_applied() -> None:
    page = _text_page()
    result = DocumentScanner(mode=EnhanceMode.RAW, auto_orient=False, rotate=180).scan(page)
    assert result.rotation == 180


# ----------------------------------------------------------------------- PDF
def _pdf_page_count(data: bytes) -> int:
    return len(re.findall(rb"/Type\s*/Page(?!s)", data))


def test_pdf_exporter_writes_all_pages(tmp_path: Path) -> None:
    exporter = PdfExporter()
    exporter.add_page(np.full((400, 300), 255, np.uint8))                 # bilevel -> PNG
    exporter.add_page(np.random.default_rng(0).integers(0, 255, (400, 300), dtype=np.uint8))  # gray -> JPEG
    exporter.add_page(np.full((300, 400, 3), 180, np.uint8))              # colour -> JPEG
    out = exporter.save(tmp_path / "out.pdf")
    data = out.read_bytes()
    assert data.startswith(b"%PDF") and _pdf_page_count(data) == 3


def test_pdf_exporter_rejects_empty() -> None:
    with pytest.raises(ValueError):
        PdfExporter().to_bytes()


# ----------------------------------------------------------------------- CLI
def test_cli_batch_with_preview(mock_dataset: tuple[Path, dict[str, dict]], tmp_path: Path) -> None:
    from cli import app

    folder, truth = mock_dataset
    pdf = tmp_path / "scans.pdf"
    previews = tmp_path / "previews"
    result = CliRunner().invoke(
        app, ["batch", str(folder), "-o", str(pdf), "--preview", "--preview-dir", str(previews), "-w", "2"]
    )
    assert result.exit_code == 0, result.output
    assert _pdf_page_count(pdf.read_bytes()) == len(truth)
    assert len(list(previews.glob("*_preview.jpg"))) == len(truth)
    montage = cv2.imread(str(previews / "preview_comparison.png"))
    assert montage is not None and montage.shape[1] == 1600


def test_cli_evaluate_reports_metrics(mock_dataset: tuple[Path, dict[str, dict]], tmp_path: Path) -> None:
    import json

    from cli import app

    folder, _ = mock_dataset
    report = tmp_path / "metrics.json"
    result = CliRunner().invoke(app, ["evaluate", str(folder), "--report", str(report)])
    assert result.exit_code == 0, result.output
    metrics = json.loads(report.read_text())
    assert metrics["images"] == 12 and metrics["detection_rate_pct"] >= 85.0
