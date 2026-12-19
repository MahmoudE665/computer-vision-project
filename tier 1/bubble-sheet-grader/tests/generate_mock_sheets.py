"""Synthetic bubble-sheet generator.

Creates a class of realistic "phone photo" answer sheets: each sheet is rendered
on the canonical layout, pencil-filled according to a simple item-response model,
then rotated, perspective-warped, unevenly lit, blurred, noised and JPEG-compressed
on a desk-coloured background. A few sheets get deliberate problems (double marks,
faint/partial marks next to a full mark, a lone faint mark) so the manual-review
path can be tested.

Usage:
    python tests/generate_mock_sheets.py --out data/mock --n 30 --seed 7

Outputs:
    <out>/sheets/S001.jpg ...   synthetic scans
    <out>/answer_key.json       the answer key
    <out>/ground_truth.json     intended responses + questions that must be flagged
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Literal

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from grader.layout import DEFAULT_LAYOUT, SheetLayout  # noqa: E402

MarkKind = Literal["full", "partial"]
Marks = dict[int, list[tuple[int, MarkKind]]]  # question index -> [(option index, kind)]

# (sheet index, question index, problem) - indices wrap for small classes
INJECTED_PROBLEMS: list[tuple[int, int, str]] = [
    (2, 4, "double"),
    (6, 1, "double"),
    (6, 13, "full+partial"),
    (11, 8, "partial_only"),
    (17, 19, "triple"),
]


def render_sheet(
    marks: Marks,
    student_id: str = "S000",
    layout: SheetLayout = DEFAULT_LAYOUT,
    rng: np.random.Generator | None = None,
    title: str = "CS 101 - Midterm Quiz",
) -> np.ndarray:
    """Draw a clean grayscale answer sheet on the canonical layout.

    Args:
        marks: Pencil marks to draw, keyed by zero-based question index.
        student_id: Printed on the sheet header.
        layout: Sheet geometry.
        rng: Random generator for pencil jitter (deterministic if seeded).
        title: Exam title printed at the top.
    """
    rng = rng or np.random.default_rng(0)
    img = np.full((layout.height, layout.width), 255, dtype=np.uint8)
    s, m = layout.marker_size, layout.marker_margin
    for x, y in ((m, m), (layout.width - m - s, m), (layout.width - m - s, layout.height - m - s), (m, layout.height - m - s)):
        cv2.rectangle(img, (x, y), (x + s - 1, y + s - 1), 0, -1)

    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(img, title, (150, 150), font, 1.0, 30, 2, cv2.LINE_AA)
    cv2.putText(img, f"Name: ______________________   ID: {student_id}", (150, 205), font, 0.65, 40, 1, cv2.LINE_AA)
    cv2.putText(img, "Fill ONE bubble completely per question. Erase cleanly.", (150, 250), font, 0.5, 70, 1, cv2.LINE_AA)

    r = layout.bubble_radius
    for col in range(layout.columns):
        for o, letter in enumerate(layout.options):
            x = layout.column_x[col] + o * layout.option_spacing
            cv2.putText(img, letter, (x - 6, layout.grid_top - 34), font, 0.5, 60, 1, cv2.LINE_AA)
    for q in range(layout.num_questions):
        x0, y0 = layout.bubble_center(q, 0)
        cv2.putText(img, f"{q + 1:>2}.", (x0 - 72, y0 + 6), font, 0.55, 40, 1, cv2.LINE_AA)
        for o in range(layout.num_options):
            cv2.circle(img, layout.bubble_center(q, o), r, 60, 2, cv2.LINE_AA)

    for q, entries in marks.items():
        for o, kind in entries:
            cx, cy = layout.bubble_center(q, o)
            cx += int(rng.integers(-2, 3))
            cy += int(rng.integers(-2, 3))
            shade = int(rng.integers(20, 75))
            if kind == "full":
                cv2.circle(img, (cx, cy), r - 2 + int(rng.integers(-1, 2)), shade, -1, cv2.LINE_AA)
            elif rng.random() < 0.5:  # a slash / tick through the bubble
                d = int(0.6 * r)
                cv2.line(img, (cx - d, cy + d), (cx + d, cy - d), shade, 7, cv2.LINE_AA)
            else:  # a small dot, as if the student started to fill and stopped
                cv2.circle(img, (cx, cy), int(0.45 * r), shade, -1, cv2.LINE_AA)
    return img


def photograph(sheet: np.ndarray, rng: np.random.Generator, strength: float = 1.0) -> np.ndarray:
    """Simulate a phone photo / crooked scan of a clean sheet.

    Applies rotation (up to +/-8 deg), scale, perspective jitter, a dark desk
    background, an illumination gradient, blur, Gaussian noise and JPEG artefacts.

    Returns:
        BGR uint8 image.
    """
    h, w = sheet.shape
    cw, ch = int(w * 1.3), int(h * 1.3)
    angle = np.deg2rad(rng.uniform(-8, 8) * strength)
    scale = rng.uniform(0.88, 1.04)
    page = np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float32)
    centred = (page - [w / 2, h / 2]) * scale
    rot = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    dst = centred @ rot.T + [cw / 2 + rng.uniform(-20, 20), ch / 2 + rng.uniform(-20, 20)]
    dst += rng.normal(0, 0.018 * w * strength, size=dst.shape)  # perspective
    bg = int(rng.integers(60, 110))
    warped = cv2.warpPerspective(sheet, cv2.getPerspectiveTransform(page, dst.astype(np.float32)),
                                 (cw, ch), flags=cv2.INTER_LINEAR, borderValue=bg)

    gx, gy = rng.uniform(-1, 1, size=2)
    yy, xx = np.mgrid[0:ch, 0:cw].astype(np.float32)
    light = 0.9 + 0.12 * strength * (gx * (xx / cw - 0.5) + gy * (yy / ch - 0.5))
    lit = np.clip(warped.astype(np.float32) * light, 0, 255).astype(np.uint8)
    lit = cv2.GaussianBlur(lit, (3, 3), 0.8)
    noise = rng.normal(0, 6 * strength, size=lit.shape).astype(np.float32)
    noisy = np.clip(lit.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    bgr = cv2.cvtColor(noisy, cv2.COLOR_GRAY2BGR)
    tint = np.array([0.93, 0.98, 1.0], dtype=np.float32)  # warm paper / indoor light
    bgr = np.clip(bgr.astype(np.float32) * tint, 0, 255).astype(np.uint8)
    ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 82])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR) if ok else bgr


def make_answer_key(layout: SheetLayout, rng: np.random.Generator) -> list[str]:
    """Random answer key with one letter per question."""
    return [layout.options[i] for i in rng.integers(0, layout.num_options, layout.num_questions)]


def simulate_class(
    n_students: int, key: list[str], layout: SheetLayout, rng: np.random.Generator
) -> list[dict]:
    """Simulate student answers with a 2-parameter logistic item-response model.

    Each item has a difficulty and one "attractive" distractor so the item
    analysis has realistic structure. Deliberate problems from
    :data:`INJECTED_PROBLEMS` are added afterwards.

    Returns:
        One dict per student with ``student_id``, ``marks``, ``responses`` (truth)
        and ``expected_flags`` (1-based question numbers).
    """
    q_count, opts = layout.num_questions, layout.num_options
    ability = rng.normal(0, 1, n_students)
    difficulty = rng.permutation(np.linspace(-2.6, 1.4, q_count))
    attractive = [
        int(rng.choice([o for o in range(opts) if layout.options[o] != key[q]])) for q in range(q_count)
    ]
    students: list[dict] = []
    for s in range(n_students):
        marks: Marks = {}
        responses: list[str] = []
        for q in range(q_count):
            p = 1 / (1 + np.exp(-1.7 * (ability[s] - difficulty[q])))
            if rng.random() < 0.02:
                responses.append("")
                continue
            if rng.random() < p:
                o = layout.options.index(key[q])
            else:
                choices = [o for o in range(opts) if layout.options[o] != key[q]]
                weights = np.array([3.0 if o == attractive[q] else 1.0 for o in choices])
                o = int(rng.choice(choices, p=weights / weights.sum()))
            marks[q] = [(o, "full")]
            responses.append(layout.options[o])
        students.append({"student_id": f"S{s + 1:03d}", "marks": marks,
                         "responses": responses, "expected_flags": []})

    for sheet_idx, q, problem in INJECTED_PROBLEMS:
        st = students[sheet_idx % n_students]
        q %= q_count
        current = st["marks"].get(q, [])
        base = current[0][0] if current else int(rng.integers(0, opts))
        others = [o for o in range(opts) if o != base]
        if problem == "double":
            st["marks"][q] = [(base, "full"), (others[1], "full")]
        elif problem == "triple":
            st["marks"][q] = [(base, "full"), (others[0], "full"), (others[2], "full")]
        elif problem == "full+partial":
            st["marks"][q] = [(base, "full"), (others[-1], "partial")]
        elif problem == "partial_only":
            st["marks"][q] = [(base, "partial")]
        st["responses"][q] = "?"
        if q + 1 not in st["expected_flags"]:
            st["expected_flags"].append(q + 1)
    return students


def generate_dataset(
    out_dir: str | Path,
    n_students: int = 30,
    seed: int = 7,
    strength: float = 1.0,
    layout: SheetLayout = DEFAULT_LAYOUT,
) -> dict:
    """Write sheets, answer key and ground truth to ``out_dir``.

    Returns:
        A dict with the paths written and the number of sheets with problems.
    """
    out = Path(out_dir)
    sheets_dir = out / "sheets"
    sheets_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    key = make_answer_key(layout, rng)
    students = simulate_class(n_students, key, layout, rng)

    truth: dict[str, dict] = {}
    for st in students:
        clean = render_sheet(st["marks"], st["student_id"], layout, rng)
        cv2.imwrite(str(sheets_dir / f"{st['student_id']}.jpg"), photograph(clean, rng, strength))
        truth[st["student_id"]] = {"responses": st["responses"],
                                   "expected_flags": sorted(st["expected_flags"])}

    key_path = out / "answer_key.json"
    key_path.write_text(json.dumps({"title": "CS 101 - Midterm Quiz", "options": layout.options,
                                    "answers": key}, indent=2), encoding="utf-8")
    truth_path = out / "ground_truth.json"
    truth_path.write_text(json.dumps(truth, indent=2), encoding="utf-8")
    return {
        "sheets_dir": sheets_dir,
        "answer_key": key_path,
        "ground_truth": truth_path,
        "sheets": n_students,
        "sheets_with_problems": sum(1 for t in truth.values() if t["expected_flags"]),
    }


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=Path("data/mock"), help="output folder")
    parser.add_argument("--n", type=int, default=30, help="number of students")
    parser.add_argument("--seed", type=int, default=7, help="random seed")
    parser.add_argument("--strength", type=float, default=1.0, help="distortion strength multiplier")
    args = parser.parse_args()
    info = generate_dataset(args.out, args.n, args.seed, args.strength)
    print(f"Wrote {info['sheets']} sheets ({info['sheets_with_problems']} with deliberate problems) "
          f"to {info['sheets_dir']}")
    print(f"Answer key:   {info['answer_key']}\nGround truth: {info['ground_truth']}")


if __name__ == "__main__":
    main()
