# Automated Bubble-Sheet Exam Grader

**What:** A Python command-line tool that grades photographed or scanned multiple-choice answer sheets for university quizzes and exams. It straightens each sheet using four corner markers, reads every bubble, scores each student against a JSON answer key, and exports a CSV gradebook plus a JSON item-analysis report with facility (difficulty), discrimination, point-biserial and KR-20 statistics. **Why:** Hand-marking hundreds of bubble sheets is slow, and commercial OMR scanners are expensive. Many cheap OMR scripts have a worse flaw: they quietly grade double marks and half-erased bubbles as if they were clean answers. This grader refuses to guess. Any question with multiple marks or a partial/faint mark is held out of the score and copied to a `review/` folder, with red/yellow boxes drawn on the sheet, so a person makes the final call.

| Input: angled, noisy phone photo | Graded sheet | Flagged for manual review |
|---|---|---|
| ![Raw synthetic input sheet](results/input_sample.jpg) | ![Annotated graded sheet](results/graded_sample.png) | ![Flagged review sheet](results/flagged_sample.png) |
| Rotated, perspective-warped, unevenly lit, blurred, noisy JPEG | Green = correct, red = wrong, thin green = the right answer the student missed | Red = full marks in conflict, yellow = partial/faint mark |

## Pipeline

```
image ─► rectify.py ─────────────► bubbles.py ─────────────────────────────► analytics.py
         Otsu → find 4 solid         adaptive threshold → bubble contours      score vs answer key
         convex-quad markers →       → snap template to contours →             facility / discrimination
         order TL,TR,BR,BL →         fill ratio inside 0.7r disc →             point-biserial / KR-20
         homography → warp to        answered | blank | multiple | ambiguous   CSV gradebook + JSON report
         canonical 1000×1150
```

| Module | Responsibility |
|---|---|
| `grader/layout.py` | Canonical sheet geometry, shared by the generator and the grader |
| `grader/rectify.py` | Corner-marker detection and homography rectification |
| `grader/bubbles.py` | Adaptive thresholding, bubble contour detection, fill-ratio scoring, ambiguity classification |
| `grader/analytics.py` | Answer-key scoring, item analysis, CSV/JSON export |
| `grader/annotate.py` | Graded and manual-review overlays |
| `grader/pipeline.py` | One-call grading of a single image |
| `main.py` | Typer CLI: `grade` and `evaluate` |
| `tests/generate_mock_sheets.py` | Synthetic class generator (angled, noisy, with deliberately ambiguous sheets) |

**Decision rule (per question):** a bubble is *marked* when its fill ratio is ≥ 0.75 and *partial* when it is between 0.20 and 0.75.
- Two or more marked bubbles → `multiple`.
- Any partial bubble → `ambiguous`.
- Exactly one marked bubble → `answered`.
- No marked or partial bubbles → `blank` (graded as wrong, not flagged).

Flagged questions count as neither right nor wrong. The sheet's score is labelled *provisional* until a person resolves them.

The thresholds come from measurements, not guesses. I measured 12,000 bubbles on 120 synthetic sheets at distortion strengths of 1.0, 1.3 and 1.6:

| Bubble type | Fill ratio range |
|---|---|
| Full fills | 0.94 – 1.00 |
| Partial marks (slashes, dots) | 0.49 – 0.57 |
| Empty bubbles | 0.00 – 0.012 |

The cut-offs sit inside the two gaps. My first guess of 0.55 sat right inside the partial-mark band and missed one planted faint mark. Measuring the distribution is what caught it.

## Results from the sandbox run

All numbers below were measured on a run of `tests/generate_mock_sheets.py --n 30 --seed 7`. The raw files are in [`results/evaluation.json`](results/evaluation.json) and [`results/item_analysis.json`](results/item_analysis.json).

**Grading accuracy against ground truth** (30 sheets × 20 questions = 600 question decisions)

| Metric | Value |
|---|---|
| Sheets rectified | 30 / 30 |
| Question decision accuracy | **100.0 %** (600 / 600) |
| Student scores matching ground truth exactly | **100.0 %** (30 / 30) |
| Planted problems flagged | **5 / 5** (recall 1.00) |
| False flags on clean answers | **0** (precision 1.00) |
| Rectification failures in a 120-sheet stress test up to 1.6× distortion (≈ ±13° rotation) | 0 |

**Flagged for manual review: 4 sheets, 5 questions**

| Sheet | Question | Reason | Box colour |
|---|---|---|---|
| S003 | Q5 | multiple marks: B, C | red |
| S007 | Q2 | multiple marks: B, D | red |
| S007 | Q14 | marked C; partial/faint E | red + yellow |
| S012 | Q9 | partial/faint C (lone faint mark) | yellow |
| S018 | Q20 | multiple marks: A, B, D | red |

**Item-analysis summary**

| Statistic | Value |
|---|---|
| Mean score | 9.8 / 20 (49.0 %) |
| Median | 11 |
| SD | 3.75 |
| Range | 2 – 15 |
| KR-20 reliability | **0.797** |
| Mean facility index | 0.494 |
| Difficulty mix (easy p ≥ 0.8 / moderate / hard p ≤ 0.3) | 4 / 10 / 6 |

- **Easiest items:** Q5 (p = 0.90), Q1 (0.83) and Q15 (0.83).
- **Hardest items:** Q7 (p = 0.00), Q19 (0.03) and Q12 (0.10).
- **Items to revise:**
  - Q1 is easy but barely separates strong from weak students (D = 0.13).
  - Q19 has a negative point-biserial (−0.14), which is the classic sign of a mis-keyed or misleading item.
  - Q7 was answered correctly by nobody.
- Eight items have at least one distractor that no student chose (for example Q1: A and D), so those options are doing no work.

> These figures come from synthetic sheets, where the ground truth is known exactly. Real scans have creased paper, stray pen marks and smudged erasures, so treat 100 % as an upper bound and keep the review folder in the loop.

## How to run

```bash
pip install -r requirements.txt
python tests/generate_mock_sheets.py --out data/mock --n 30 --seed 7
python main.py grade data/mock/sheets --key data/mock/answer_key.json --out output --samples results
python main.py evaluate output --truth data/mock/ground_truth.json --key data/mock/answer_key.json
pytest
```

The `grade` command writes:
- `output/gradebook.csv`: one row per student with score, percent, blanks, review status and the raw response to every question.
- `output/item_analysis.json`: the item-analysis report.
- `output/annotated/`: every graded sheet with its overlay.
- `output/review/`: the flagged sheets plus `review_manifest.json`.

A sheet whose corner markers can't be found is also copied to `review/` instead of being skipped. To grade real exams, print sheets that match `grader/layout.py`, photograph or scan them into a folder, and write an answer key like this:

```json
{"title": "CS 101 Midterm", "options": "ABCDE", "answers": ["B", "D", "A", "..."]}
```

## Tests

There are 24 pytest tests, and all of them pass in about 3 s. They cover:
- corner ordering and marker detection;
- rectification at three distortion strengths;
- fill ratios, contour snapping and every classification branch;
- detection of multiple, partial and blank marks on warped photos;
- facility, discrimination and KR-20 on hand-checked data;
- CSV/JSON export;
- an end-to-end CLI run that generates, grades and evaluates a class.

## What I learned

The hard part of OMR is not finding the filled bubbles. It is choosing what to do when the evidence is unclear: a grader that is honest about uncertainty and sends 5 questions to a human beats one that is confidently wrong about them. Measuring the full / partial / empty fill-ratio distributions before choosing thresholds turned a fragile magic number (0.55) into a decision boundary with a wide margin on both sides.

## Limitations and next steps

- It assumes the sheet is roughly upright (tested up to ±13° of rotation). A fifth, asymmetric orientation marker would allow handling sheets photographed upside down.
- The student ID comes from the file name. An ID bubble grid would remove that manual step.
- The answer key is single-answer only. Multi-select questions and weighted scoring would be straightforward to add in `analytics.py`.

## Built with

- [Python 3.10+](https://www.python.org/) (developed on 3.13)
- [OpenCV](https://opencv.org/) (`opencv-python-headless`): thresholding, contours, homography and drawing
- [NumPy](https://numpy.org/): fill-ratio maths and item statistics
- [Typer](https://typer.tiangolo.com/): the command-line interface
- [pytest](https://pytest.org/): the test suite

## License

[MIT](LICENSE)
