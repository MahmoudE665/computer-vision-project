"""Command-line interface for the Automatic Document & ID Scanner.

Examples::

    python cli.py scan photo.jpg -o scanned.png --preview
    python cli.py batch photos/ -o scans.pdf --preview --workers 4
    python cli.py evaluate mock_docs/ --ground-truth mock_docs/ground_truth.json
"""

from __future__ import annotations

import json
import os
import sys
import time
from collections import Counter
from collections.abc import Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Annotated

# Allow `python cli.py ...` from a fresh clone without installing the package.
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import typer  # noqa: E402
from rich.console import Console  # noqa: E402
from rich.progress import BarColumn, MofNCompleteColumn, Progress, TextColumn, TimeElapsedColumn  # noqa: E402
from rich.table import Table  # noqa: E402

from scanner import (  # noqa: E402
    DocumentScanner,
    EnhanceMode,
    PageSize,
    PdfExporter,
    ScanResult,
    iter_images,
    make_preview,
    order_corners,
)

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    help="Detect, flatten and clean up photographed documents and ID cards.",
)
console = Console()

ModeOpt = Annotated[EnhanceMode, typer.Option("--mode", "-m", help="Output style.", case_sensitive=False)]
SnapOpt = Annotated[bool, typer.Option("--snap/--no-snap", help="Snap to A4 / Letter / ID-1 proportions when close.")]
OrientOpt = Annotated[bool, typer.Option("--auto-orient/--no-auto-orient", help="Turn pages whose text runs vertically.")]
RotateOpt = Annotated[int, typer.Option("--rotate", help="Extra clockwise rotation for every page: 0, 90, 180 or 270.")]


def _scan_many(scanner: DocumentScanner, paths: list[Path], workers: int) -> Iterator[ScanResult]:
    """Scan ``paths`` in order using a thread pool, in bounded chunks.

    OpenCV releases the GIL, so threads give real parallelism. Chunking keeps
    at most ``2 * workers`` full-resolution results in memory at a time.
    """
    if workers <= 1:
        for p in paths:
            yield scanner.scan_file(p)
        return
    chunk = workers * 2
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i in range(0, len(paths), chunk):
            yield from pool.map(scanner.scan_file, paths[i : i + chunk])


def _montage(previews: Iterable[np.ndarray], width: int = 1600) -> np.ndarray:
    """Stack preview images vertically at a common width with spacing."""
    rows = []
    for img in previews:
        h, w = img.shape[:2]
        rows.append(cv2.resize(img, (width, round(h * width / w)), interpolation=cv2.INTER_AREA))
        rows.append(np.full((16, width, 3), 255, dtype=np.uint8))
    return cv2.vconcat(rows[:-1])


@app.command()
def scan(
    image: Annotated[Path, typer.Argument(exists=True, dir_okay=False, help="Photo of a document.")],
    output: Annotated[Path, typer.Option("--output", "-o", help="Scanned image (.png/.jpg) or .pdf.")] = Path("scanned.png"),
    mode: ModeOpt = EnhanceMode.BW,
    snap: SnapOpt = True,
    auto_orient: OrientOpt = True,
    rotate: RotateOpt = 0,
    preview: Annotated[bool, typer.Option("--preview", help="Also save a side-by-side before/after image.")] = False,
) -> None:
    """Scan a single photo."""
    scanner = DocumentScanner(mode=mode, snap_aspect=snap, auto_orient=auto_orient, rotate=rotate)
    result = scanner.scan_file(image)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.suffix.lower() == ".pdf":
        exporter = PdfExporter()
        exporter.add_page(result.enhanced)
        exporter.save(output)
    else:
        cv2.imwrite(str(output), result.enhanced)
    console.print(f"[green]Saved[/] {output}  ({result.method.value}, conf {result.score:.2f}, {result.elapsed_ms:.0f} ms)")
    if preview:
        prev_path = output.with_name(f"{output.stem}_preview.jpg")
        cv2.imwrite(str(prev_path), make_preview(result), [cv2.IMWRITE_JPEG_QUALITY, 90])
        console.print(f"[green]Preview[/] {prev_path}")


@app.command()
def batch(
    folder: Annotated[Path, typer.Argument(exists=True, file_okay=False, help="Folder of photos.")],
    output: Annotated[Path, typer.Option("--output", "-o", help="Output PDF path.")] = Path("output/scans.pdf"),
    mode: ModeOpt = EnhanceMode.BW,
    snap: SnapOpt = True,
    auto_orient: OrientOpt = True,
    rotate: RotateOpt = 0,
    page_size: Annotated[PageSize, typer.Option("--page-size", case_sensitive=False, help="PDF page size.")] = PageSize.A4,
    preview: Annotated[bool, typer.Option("--preview", help="Save side-by-side before/after images.")] = False,
    preview_dir: Annotated[Path | None, typer.Option(help="Where previews go (default: next to the PDF).")] = None,
    montage_count: Annotated[int, typer.Option(help="Previews stacked into preview_comparison.png.")] = 4,
    workers: Annotated[int, typer.Option("--workers", "-w", min=1, help="Parallel worker threads.")] = min(4, os.cpu_count() or 1),
) -> None:
    """Scan every photo in FOLDER into one multi-page PDF."""
    paths = list(iter_images(folder))
    if not paths:
        console.print(f"[red]No images found in {folder}[/]")
        raise typer.Exit(code=1)

    scanner = DocumentScanner(mode=mode, snap_aspect=snap, auto_orient=auto_orient, rotate=rotate)
    exporter = PdfExporter(page_size=page_size)
    prev_dir = preview_dir or output.parent / "previews"
    if preview:
        prev_dir.mkdir(parents=True, exist_ok=True)

    methods: Counter[str] = Counter()
    times: list[float] = []
    low_conf: list[str] = []
    no_border: list[str] = []
    montage_rows: list[np.ndarray] = []
    t0 = time.perf_counter()

    columns = (TextColumn("[bold]Scanning"), BarColumn(), MofNCompleteColumn(), TimeElapsedColumn())
    with Progress(*columns, console=console) as progress:
        task = progress.add_task("scan", total=len(paths))
        for result in _scan_many(scanner, paths, workers):
            exporter.add_page(result.enhanced)
            methods[result.method.value] += 1
            times.append(result.elapsed_ms)
            name_ = result.source.name if result.source else "?"
            if result.method.value == "full_frame":
                no_border.append(name_)
            elif result.score < 0.5:
                low_conf.append(name_)
            if preview:
                img = make_preview(result)
                name = result.source.stem if result.source else f"page_{len(exporter)}"
                cv2.imwrite(str(prev_dir / f"{name}_preview.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 88])
                if len(montage_rows) < montage_count:
                    montage_rows.append(img)
            progress.advance(task)

    exporter.save(output)
    total = time.perf_counter() - t0

    table = Table(title="Batch summary", show_header=False)
    table.add_row("Pages", str(len(exporter)))
    table.add_row("PDF", f"{output}  ({output.stat().st_size / 1e6:.1f} MB)")
    table.add_row("Corner method", ", ".join(f"{k}: {v}" for k, v in methods.most_common()))
    table.add_row("Per-image latency", f"median {np.median(times):.0f} ms, p95 {np.percentile(times, 95):.0f} ms")
    table.add_row("Wall time", f"{total:.1f} s  ({len(paths) / total:.1f} img/s, {workers} workers)")
    if low_conf:
        table.add_row("Low confidence", ", ".join(low_conf))
    if no_border:
        table.add_row("No border found", ", ".join(no_border) + "  (page fills the frame; scanned as-is)")
    if preview and montage_rows:
        montage_path = prev_dir / "preview_comparison.png"
        cv2.imwrite(str(montage_path), _montage(montage_rows))
        table.add_row("Previews", f"{prev_dir}/  (montage: {montage_path.name})")
    console.print(table)


@app.command()
def evaluate(
    folder: Annotated[Path, typer.Argument(exists=True, file_okay=False, help="Folder of generated mock photos.")],
    ground_truth: Annotated[Path | None, typer.Option(help="JSON from tests/generate_mock_doc.py.")] = None,
    tolerance: Annotated[float, typer.Option(help="Success if every corner is within this % of the image diagonal.")] = 2.0,
    report: Annotated[Path | None, typer.Option(help="Optional path to write metrics JSON.")] = None,
) -> None:
    """Measure corner-detection accuracy and speed against synthetic ground truth."""
    gt_path = ground_truth or folder / "ground_truth.json"
    truth: dict[str, dict] = json.loads(gt_path.read_text())
    scanner = DocumentScanner()

    errors_px, errors_pct, times, per_image = [], [], [], []
    successes = 0
    methods: Counter[str] = Counter()
    for name, info in truth.items():
        result = scanner.scan_file(folder / name)
        gt = order_corners(np.array(info["corners"], dtype=np.float32))
        h, w = result.original.shape[:2]
        diag = float(np.hypot(w, h))
        err = np.linalg.norm(result.corners - gt, axis=1)
        mean_px = float(err.mean())
        ok = bool(err.max() / diag * 100 <= tolerance)
        successes += ok
        errors_px.append(mean_px)
        errors_pct.append(mean_px / diag * 100)
        times.append(result.elapsed_ms)
        methods[result.method.value] += 1
        per_image.append({"file": name, "kind": info.get("kind"), "mean_err_px": round(mean_px, 2),
                          "max_err_px": round(float(err.max()), 2), "ok": ok, "method": result.method.value,
                          "ms": round(result.elapsed_ms, 1)})

    n = len(truth)
    metrics = {
        "images": n,
        "detection_rate_pct": round(100 * successes / n, 1),
        "tolerance_pct_of_diagonal": tolerance,
        "mean_corner_error_px": round(float(np.mean(errors_px)), 2),
        "median_corner_error_px": round(float(np.median(errors_px)), 2),
        "mean_corner_error_pct_diag": round(float(np.mean(errors_pct)), 3),
        "median_latency_ms": round(float(np.median(times)), 1),
        "p95_latency_ms": round(float(np.percentile(times, 95)), 1),
        "methods": dict(methods),
        "per_image": per_image,
    }

    table = Table(title=f"Corner accuracy on {n} synthetic photos", show_header=False)
    table.add_row("Detection rate", f"{metrics['detection_rate_pct']}%  (all corners within {tolerance}% of diagonal)")
    table.add_row("Mean corner error", f"{metrics['mean_corner_error_px']} px  ({metrics['mean_corner_error_pct_diag']}% of diagonal)")
    table.add_row("Median corner error", f"{metrics['median_corner_error_px']} px")
    table.add_row("Latency / image", f"median {metrics['median_latency_ms']} ms, p95 {metrics['p95_latency_ms']} ms")
    table.add_row("Corner method", ", ".join(f"{k}: {v}" for k, v in methods.most_common()))
    console.print(table)
    if report:
        report.parent.mkdir(parents=True, exist_ok=True)
        report.write_text(json.dumps(metrics, indent=2))
        console.print(f"[green]Metrics written to[/] {report}")


if __name__ == "__main__":
    app()
