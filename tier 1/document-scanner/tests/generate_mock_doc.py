"""Synthetic "angled phone photo" generator with exact ground-truth corners.

Lets the repo be tested immediately, with no external dataset and no personal
data: every document, ID card, name and number is procedurally invented and
marked SPECIMEN.

Each scene randomises:

* **Document type** - A4 letter, US-Letter form with a table, or an ID-1 card.
* **Background** - wood grain, fabric, plain desk, dark desk, or a light-grey
  desk with deliberately low contrast against the paper.
* **Pose** - in-plane rotation up to +/-30 deg plus independent corner jitter
  (perspective tilt), with the page 35-75 % of the frame.
* **Lighting** - directional gradient, optional hard shadow (e.g. a phone or
  hand), colour cast, global exposure, sensor noise, defocus blur and JPEG
  compression.

Usage::

    python tests/generate_mock_doc.py --out mock_docs --count 40 --seed 7

Writes ``mock_XXX.jpg`` files plus ``ground_truth.json`` mapping each file to
its corners (TL, TR, BR, BL, in pixels) and document kind.
"""

from __future__ import annotations

import json
import string
from pathlib import Path
from typing import Annotated

import cv2
import numpy as np
import typer
from numpy.typing import NDArray

ImageU8 = NDArray[np.uint8]

FONT = cv2.FONT_HERSHEY_SIMPLEX
INK = (35, 30, 30)


# ----------------------------------------------------------------- documents
def _words(rng: np.random.Generator, n: int) -> str:
    """Random pseudo-words (no real text, no personal data)."""
    letters = np.array(list(string.ascii_lowercase))
    return " ".join("".join(rng.choice(letters, rng.integers(2, 9))) for _ in range(n))


def _paragraphs(img: ImageU8, rng: np.random.Generator, x0: int, y0: int, x1: int, y1: int, scale: float) -> None:
    """Fill a box with lines of fake text."""
    line_h = int(34 * scale)
    y = y0
    while y < y1:
        text = _words(rng, int(rng.integers(6, 12)))
        (tw, _), _ = cv2.getTextSize(text, FONT, 0.75 * scale, 2)
        while tw > x1 - x0 and len(text) > 4:
            text = text[: int(len(text) * 0.85)]
            (tw, _), _ = cv2.getTextSize(text, FONT, 0.75 * scale, 2)
        cv2.putText(img, text, (x0, y), FONT, 0.75 * scale, INK, 2, cv2.LINE_AA)
        y += line_h
        if rng.random() < 0.12:
            y += line_h  # paragraph break


def render_letter(rng: np.random.Generator) -> ImageU8:
    """A4 page (1000 x 1414) with heading, paragraphs and a signature."""
    w, h = 1000, 1414
    paper = int(rng.integers(238, 256))
    img = np.full((h, w, 3), (paper, paper, paper - int(rng.integers(0, 10))), dtype=np.uint8)
    cv2.putText(img, "SPECIMEN DOCUMENT", (80, 140), FONT, 1.6, INK, 4, cv2.LINE_AA)
    cv2.line(img, (80, 170), (w - 80, 170), INK, 3)
    cv2.putText(img, f"Ref. {rng.integers(10000, 99999)}-{rng.integers(100, 999)}", (80, 230), FONT, 0.8, INK, 2, cv2.LINE_AA)
    _paragraphs(img, rng, 80, 300, w - 80, h - 260, 1.0)
    pts = np.array([[700 + i * 6, 1250 + int(18 * np.sin(i / 3.0))] for i in range(40)], dtype=np.int32)
    cv2.polylines(img, [pts], False, (120, 40, 20), 3, cv2.LINE_AA)
    return img


def render_form(rng: np.random.Generator) -> ImageU8:
    """US-Letter page (1000 x 1294) with a ruled table and checkboxes."""
    w, h = 1000, 1294
    img = np.full((h, w, 3), 248, dtype=np.uint8)
    cv2.rectangle(img, (0, 0), (w, 120), (200, 120, 40), -1)
    cv2.putText(img, "APPLICATION FORM - SPECIMEN", (60, 80), FONT, 1.2, (255, 255, 255), 3, cv2.LINE_AA)
    rows, cols = 8, 3
    tx0, ty0, tw, th = 60, 200, w - 120, 520
    for r in range(rows + 1):
        y = ty0 + r * th // rows
        cv2.line(img, (tx0, y), (tx0 + tw, y), INK, 2)
    for c in range(cols + 1):
        x = tx0 + c * tw // cols
        cv2.line(img, (x, ty0), (x, ty0 + th), INK, 2)
    for r in range(rows):
        for c in range(cols):
            cv2.putText(img, _words(rng, 2)[:12], (tx0 + c * tw // cols + 14, ty0 + r * th // rows + 44),
                        FONT, 0.7, INK, 2, cv2.LINE_AA)
    for i in range(4):
        y = 820 + i * 60
        cv2.rectangle(img, (60, y - 26), (90, y + 4), INK, 2)
        if rng.random() < 0.5:
            cv2.line(img, (64, y - 10), (74, y), (30, 30, 160), 3)
            cv2.line(img, (74, y), (88, y - 24), (30, 30, 160), 3)
        cv2.putText(img, _words(rng, 5), (110, y), FONT, 0.75, INK, 2, cv2.LINE_AA)
    _paragraphs(img, rng, 60, 1100, w - 60, h - 60, 0.9)
    return img


def render_id_card(rng: np.random.Generator) -> ImageU8:
    """ID-1 card (856 x 540, ratio 1.586) with photo box and MRZ-style lines."""
    w, h = 856, 540
    base = np.array([rng.integers(200, 245), rng.integers(215, 250), rng.integers(225, 255)], dtype=np.uint8)
    img = np.empty((h, w, 3), dtype=np.uint8)
    img[:] = base
    band = tuple(int(v) for v in rng.integers(60, 180, 3))
    cv2.rectangle(img, (0, 0), (w, 90), band, -1)
    cv2.putText(img, "IDENTITY CARD  -  SPECIMEN", (30, 60), FONT, 1.1, (255, 255, 255), 3, cv2.LINE_AA)
    # Photo placeholder: grey box with a generic head-and-shoulders silhouette.
    cv2.rectangle(img, (34, 120), (254, 400), (170, 170, 170), -1)
    cv2.circle(img, (144, 220), 52, (110, 110, 110), -1)
    cv2.ellipse(img, (144, 400), (95, 90), 0, 180, 360, (110, 110, 110), -1)
    fields = ["SURNAME", "GIVEN NAMES", "DATE OF BIRTH", "DOCUMENT NO"]
    for i, f in enumerate(fields):
        y = 145 + i * 66
        cv2.putText(img, f, (290, y), FONT, 0.5, (90, 90, 90), 1, cv2.LINE_AA)
        cv2.putText(img, _words(rng, 2).upper()[:18], (290, y + 30), FONT, 0.85, INK, 2, cv2.LINE_AA)
    mrz_chars = np.array(list(string.ascii_uppercase + string.digits + "<<<<<<"))
    for i in range(2):
        line = "".join(rng.choice(mrz_chars, 30))
        cv2.putText(img, line, (30, 455 + i * 38), cv2.FONT_HERSHEY_PLAIN, 2.0, INK, 2, cv2.LINE_AA)
    return img


RENDERERS = {"a4_letter": render_letter, "letter_form": render_form, "id_card": render_id_card}


# --------------------------------------------------------------- backgrounds
def make_background(rng: np.random.Generator, w: int, h: int) -> tuple[ImageU8, str]:
    """Random tabletop texture."""
    kind = str(rng.choice(["wood", "fabric", "desk", "dark", "lowcontrast"], p=[0.25, 0.2, 0.25, 0.15, 0.15]))
    if kind == "wood":
        y = np.arange(h, dtype=np.float32)[:, None]
        x = np.arange(w, dtype=np.float32)[None, :]
        warp = cv2.GaussianBlur(rng.normal(0, 1, (h // 8, w // 8)).astype(np.float32), (0, 0), 3)
        warp = cv2.resize(warp, (w, h)) * 40
        grain = np.sin((y + warp + 0.05 * x) / rng.uniform(6, 14)) * 0.5 + 0.5
        base = np.array([rng.uniform(60, 110), rng.uniform(100, 150), rng.uniform(150, 200)], dtype=np.float32)
        bg = base * (0.75 + 0.35 * grain[..., None])
    elif kind == "fabric":
        noise = cv2.GaussianBlur(rng.normal(0, 1, (h, w)).astype(np.float32), (0, 0), 1.5)
        base = rng.uniform(40, 200, 3).astype(np.float32)
        bg = base * (1 + 0.12 * noise[..., None])
    elif kind == "dark":
        bg = np.full((h, w, 3), rng.uniform(25, 60), dtype=np.float32) + rng.normal(0, 4, (h, w, 1))
    elif kind == "lowcontrast":
        bg = np.full((h, w, 3), rng.uniform(170, 200), dtype=np.float32) * np.array([1.0, 0.98, 0.94], dtype=np.float32)
        bg += rng.normal(0, 3, (h, w, 1))
    else:
        bg = np.empty((h, w, 3), dtype=np.float32)
        bg[:] = rng.uniform(90, 170, 3)
        bg += rng.normal(0, 3, (h, w, 1))
    return np.clip(bg, 0, 255).astype(np.uint8), kind


# ------------------------------------------------------------------- scenes
def _random_quad(rng: np.random.Generator, doc_w: int, doc_h: int, frame_w: int, frame_h: int, fill: float) -> NDArray[np.float32]:
    """Random perspective placement of a doc_w x doc_h page inside the frame."""
    for _ in range(200):
        scale = fill * min(frame_w, frame_h) / max(doc_w, doc_h)
        hw, hh = doc_w * scale / 2, doc_h * scale / 2
        rect = np.array([[-hw, -hh], [hw, -hh], [hw, hh], [-hw, hh]], dtype=np.float32)
        a = np.deg2rad(rng.uniform(-30, 30))
        rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]], dtype=np.float32)
        quad = rect @ rot.T
        # Perspective: pull two adjacent corners in, as when the phone is tilted.
        jitter = rng.uniform(-0.09, 0.09, (4, 2)).astype(np.float32) * np.array([2 * hw, 2 * hh], dtype=np.float32)
        quad += jitter
        centre = np.array([rng.uniform(0.35, 0.65) * frame_w, rng.uniform(0.35, 0.65) * frame_h], dtype=np.float32)
        quad += centre
        m = 0.03
        if (quad[:, 0].min() > m * frame_w and quad[:, 0].max() < (1 - m) * frame_w
                and quad[:, 1].min() > m * frame_h and quad[:, 1].max() < (1 - m) * frame_h):
            return quad
        fill *= 0.95
    raise RuntimeError("Could not place document in frame")


def _lighting(rng: np.random.Generator, w: int, h: int) -> NDArray[np.float32]:
    """Multiplicative illumination field (gradient, optional hard shadow, vignette)."""
    ang = rng.uniform(0, 2 * np.pi)
    xs = (np.arange(w, dtype=np.float32) / w - 0.5)[None, :]
    ys = (np.arange(h, dtype=np.float32) / h - 0.5)[:, None]
    proj = xs * np.cos(ang) + ys * np.sin(ang)
    lo = rng.uniform(0.45, 0.95)
    field = lo + (1 - lo) * (proj - proj.min()) / (proj.max() - proj.min() + 1e-6)
    r2 = xs**2 + ys**2
    field = field * (1 - rng.uniform(0, 0.35) * r2 / r2.max())
    if rng.random() < 0.4:  # hard shadow from a hand / phone
        mask = np.zeros((h, w), dtype=np.uint8)
        cx, cy = int(rng.uniform(0, w)), int(rng.uniform(0, h))
        pts = np.array([[cx + rng.uniform(-0.4, 0.4) * w, cy + rng.uniform(-0.4, 0.4) * h] for _ in range(5)], dtype=np.int32)
        cv2.fillPoly(mask, [cv2.convexHull(pts)], 255)
        soft = cv2.GaussianBlur(mask, (0, 0), rng.uniform(6, 25)).astype(np.float32) / 255
        field = field * (1 - rng.uniform(0.25, 0.45) * soft)
    return field.astype(np.float32)


def make_scene(rng: np.random.Generator) -> tuple[ImageU8, NDArray[np.float32], str, str]:
    """Create one synthetic photo.

    Returns:
        ``(photo, corners, document_kind, background_kind)`` where ``corners``
        is a ``(4, 2)`` array ordered TL, TR, BR, BL in photo pixels.
    """
    kind = str(rng.choice(list(RENDERERS), p=[0.4, 0.3, 0.3]))
    doc = RENDERERS[kind](rng)
    portrait = rng.random() < 0.6
    fw, fh = (1200, 1600) if portrait else (1600, 1200)
    bg, bg_kind = make_background(rng, fw, fh)

    fill = rng.uniform(0.45, 0.65) if kind == "id_card" else rng.uniform(0.6, 0.85)
    dh, dw = doc.shape[:2]
    quad = _random_quad(rng, dw, dh, fw, fh, fill)
    src = np.array([[0, 0], [dw - 1, 0], [dw - 1, dh - 1], [0, dh - 1]], dtype=np.float32)
    hom = cv2.getPerspectiveTransform(src, quad)
    warped = cv2.warpPerspective(doc, hom, (fw, fh), flags=cv2.INTER_LINEAR)
    mask = cv2.warpPerspective(np.full((dh, dw), 255, np.uint8), hom, (fw, fh), flags=cv2.INTER_LINEAR)

    # Soft drop shadow under the page.
    shift = np.float32([[1, 0, rng.uniform(4, 14)], [0, 1, rng.uniform(4, 14)]])
    shadow = cv2.GaussianBlur(cv2.warpAffine(mask, shift, (fw, fh)), (0, 0), 9).astype(np.float32) / 255
    scene = bg.astype(np.float32) * (1 - 0.45 * shadow[..., None])
    alpha = mask.astype(np.float32)[..., None] / 255
    scene = scene * (1 - alpha) + warped.astype(np.float32) * alpha

    scene *= _lighting(rng, fw, fh)[..., None]
    scene *= rng.uniform(0.92, 1.08, 3).astype(np.float32)  # white-balance cast
    scene *= rng.uniform(0.7, 1.1)                           # exposure
    scene += rng.normal(0, rng.uniform(1.5, 6.0), scene.shape).astype(np.float32)
    photo = np.clip(scene, 0, 255).astype(np.uint8)
    k = int(rng.choice([0, 3, 5]))
    if k:
        photo = cv2.GaussianBlur(photo, (k, k), 0)
    ok, buf = cv2.imencode(".jpg", photo, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(60, 93))])
    assert ok
    photo = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return photo, quad, kind, bg_kind


def generate_dataset(out_dir: Path, count: int = 40, seed: int = 7) -> dict[str, dict]:
    """Write ``count`` mock photos and ``ground_truth.json`` to ``out_dir``.

    Args:
        out_dir: Destination folder (created if missing).
        count: Number of photos.
        seed: RNG seed for reproducibility.

    Returns:
        The ground-truth mapping that was written.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    truth: dict[str, dict] = {}
    for i in range(count):
        photo, quad, kind, bg_kind = make_scene(rng)
        name = f"mock_{i:03d}.jpg"
        cv2.imwrite(str(out_dir / name), photo, [cv2.IMWRITE_JPEG_QUALITY, 92])
        truth[name] = {"corners": quad.round(2).tolist(), "kind": kind, "background": bg_kind}
    (out_dir / "ground_truth.json").write_text(json.dumps(truth, indent=1))
    return truth


def main(
    out: Annotated[Path, typer.Option("--out", "-o", help="Output folder.")] = Path("mock_docs"),
    count: Annotated[int, typer.Option("--count", "-n", min=1, help="Number of photos.")] = 40,
    seed: Annotated[int, typer.Option(help="Random seed.")] = 7,
) -> None:
    """Generate synthetic angled phone photos of documents and ID cards."""
    truth = generate_dataset(out, count, seed)
    kinds: dict[str, int] = {}
    for info in truth.values():
        kinds[info["kind"]] = kinds.get(info["kind"], 0) + 1
    typer.echo(f"Wrote {len(truth)} photos to {out}/ ({', '.join(f'{k}: {v}' for k, v in sorted(kinds.items()))})")


if __name__ == "__main__":
    typer.run(main)
