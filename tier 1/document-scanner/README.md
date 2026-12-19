# Automatic Document & ID Scanner

[![tests](https://github.com/<your-username>/document-scanner/actions/workflows/tests.yml/badge.svg)](https://github.com/<your-username>/document-scanner/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/python-3.13-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

**What:** a computer-vision pipeline that turns angled, unevenly lit phone photos of documents and ID cards into flat, clean, scanner-quality pages, and batch-converts a whole folder of them into one PDF. You don't click any corners: each page is found automatically. **Why:** most OpenCV "document scanner" tutorials are a single script that traces the largest contour. That breaks as soon as a corner is covered by a thumb, a shadow cuts across the page border, the desk is nearly the same colour as the paper, or the document has a coloured header band. This project rebuilds the idea as a tested, object-oriented package. It detects the page from **Hough-line intersections** rather than traced contours, scores candidates with orientation-aware edge evidence, falls back to contour approximation, and flattens the lighting before thresholding, so shadows don't turn into black blotches.

![Real iPhone photos of an ID card: detected corners on the left, scanned output on the right](results/real_id_card.jpg)

*Real output from `python cli.py batch samples/real --preview` on iPhone photos of an ID card lying on ruled notebook paper. From top to bottom: upside down at ~60° (auto-turned, `rot=90`), worn at ~35° with glare, and straight. Each label shows the detection method, the edge-support confidence and the runtime.*

> **Key result:** on 50 synthetic phone photos that were never used for tuning, all four corners landed within 2% of the image diagonal on **98% (49/50)**, with a **2.9 px median corner error** (1200×1600 photos) and **~105 ms per photo** on one CPU core. On 7 real iPhone photos, it found the ID card on all 3 card shots and correctly left the 4 full-frame notebook pages uncropped.

---

## How to run

```bash
pip install -r requirements.txt
python tests/generate_mock_doc.py --out mock_docs --count 50 --seed 314   # 50 synthetic angled photos, no personal data
python cli.py batch mock_docs -o output/scans.pdf --preview               # one PDF + before/after previews
python cli.py evaluate mock_docs --report results/metrics.json           # corner accuracy & latency vs ground truth
pytest                                                                    # 17 tests
```

To try real phone photos, run `python cli.py batch samples/real -o output/real.pdf --preview`. For your own photos, run `python cli.py batch path/to/photos -o scans.pdf --preview` or `python cli.py scan photo.jpg -o page.png`. Use `--mode color` for ID cards and anything with photos or coloured stamps, `--mode gray` for mixed pages, `--rotate 180` for photos taken upside down, and `--workers N` to scan in parallel.

---

## Measured results

![Synthetic before / after examples](results/preview_comparison.png)

*Output from `python cli.py batch mock_docs --preview`. From top to bottom: a form on a low-contrast grey desk under a hand shadow, a letter on wood grain, and an ID card on a dark desk.*

All numbers come from the commands above, run in a 2-core Linux sandbox. The raw per-image data is in [`results/metrics.json`](results/metrics.json).

| Metric (50 photos, seed 314) | Value |
|---|---|
| Corner detection rate (every corner within 2% of the diagonal) | **98.0%** (49/50) |
| Median / mean corner error | **2.88 px** / 4.96 px (0.25% of diagonal) |
| By document type | A4 letters 26/27 · forms 12/12 · ID cards 11/11 |
| Detection tier used | Hough: 50/50 (no contour or full-frame fallbacks needed) |
| Latency per photo, single-threaded | median **104 ms**, p95 283 ms |
| Batch: 50 photos → 50-page A4 PDF, 2 worker threads | **5.4 s** (9.3 photos/s), 0.4 MB PDF |

**Honest evaluation:** I tuned the parameters on four other generated sets (seeds 7, 2024, 11 and 99, 152 photos in total), and seed 314 was generated only for the final measurement. Across all 202 photos the detection rate is 95% (192/202). The synthetic scenes vary document type, desk texture (wood, fabric, plain, dark, and low-contrast grey), rotation up to ±30°, perspective tilt, lighting gradients, hard hand or phone shadows, colour casts, exposure, noise, blur and JPEG quality. They are still synthetic, though, so expect lower numbers on real photos with clutter or curled pages.

### Real phone photos

[`samples/real/`](samples/real) holds 7 real iPhone photos, downscaled to 2000 px: three shots of the back of a university ID card on ruled notebook paper, and four handwritten notebook pages. The card results are the hero image at the top of this README. These photos have no ground truth, so the results below come from visual inspection of `python cli.py batch samples/real --preview` (7 pages, 0.9 s, 0.2 MB PDF):

| Photo | What makes it hard | Result |
|---|---|---|
| IMG_8616: card, straight | White card on white paper; ruled lines run right up to the card | ✅ corners exact |
| IMG_8617: card, upside down, ~60° | Ruled lines curving with the page; card rotated past 45° | ✅ corners exact; turned upright by auto-orientation (`rot=90`) |
| IMG_8618: card, ~35°, worn | Heavy scratches and a glare patch across the bottom line | ✅ corners exact; a few letters lost under the glare |
| IMG_8612–8615: notebook pages | Page fills the frame, so there's no border to find; hand shadows; ink bleeding through from the back | ✅ correctly scanned full-frame; shadows flattened |

![Real notebook pages: shadow removal and show-through suppression](results/real_notebook.jpg)

The real photos changed two defaults. The threshold offset rose from 12 to 24 because ink bleeding through notebook paper and scratches on the card were being kept as black strokes. A text-orientation step was added because the upside-down card came out sideways.

**ID cards in colour mode.** Black-and-white thresholding is ideal for text but turns dark header bands white, so ID cards should use `--mode color`. That mode divides out one large-scale lighting field and white-balances on the paper, so the band and the photo keep their colours while shadows and colour casts are removed:

![ID card scanned with --mode color](results/id_card_color_preview.jpg)

**Known failure.** This is the one miss in the evaluation set. On strong wood grain the right-hand side locked onto the page's drop shadow instead of the paper edge, so the output keeps a sliver of desk (max corner error 50 px):

![Known failure case](results/known_failure.jpg)

---

## Pipeline

```
photo ─► EdgeDetector ─► CornerDetector ───────────────────► PerspectiveWarper ─► TextOrienter ─► Enhancer ─► PdfExporter
         (edges.py)      (geometry.py)                       (geometry.py)        (orient.py)     (enhance.py)  (pdf_export.py)
         content         Tier 1: Hough lines → quads → score homography +         turns pages     illumination   img2pdf,
         suppression +   Tier 2: contour approxPolyDP        warpPerspective,     whose text      flattening +   1-bit PNG pages
         multi-channel   Tier 3: full frame (never crashes)  A4/Letter/ID-1       runs vertically adaptive
         Canny                                               aspect snapping                      threshold
```

1. **Edges (`src/scanner/edges.py`).** The photo is downscaled to 600 px tall. A light morphological close plus a median filter erases text and ruling lines (dark *and* light strokes) while keeping the page outline. Canny then runs twice and the results are OR-ed together: an auto-thresholded pass on grey, and a low-threshold pass on the grey, B, G and R channels. This catches white paper on a light-grey desk and colour-only borders such as a blue header on a green desk. A multi-channel **structure tensor** records each edge pixel's orientation.
2. **Corners (`src/scanner/geometry.py`).**
   - `cv2.HoughLines` produces candidate lines. Non-maximum suppression handles the θ wrap-around, and a cap on lines per 6° bin stops wood grain from crowding out the page borders.
   - Lines are split into two families using doubled-angle vectors, so 1° and 179° count as neighbours. The split is deterministic.
   - Every 2×2 combination of lines forms a candidate quadrilateral. Candidates are rejected if they are non-convex, too small or have extreme angles. Survivors are scored by how much of each side lies on edges *of matching orientation*.
   - An **outward-refinement** step moves a side onto a parallel line just outside it when the neighbouring sides keep running on edges into the gap. This recovers the true border of pages and cards with a coloured header band.
3. **Rectify.** `cv2.getPerspectiveTransform` gives the 3×3 homography, and `cv2.warpPerspective` applies it. The output ratio snaps to A4 (√2), US Letter or ID-1 (85.6 × 54 mm) when it is within 8%, and a 1.2% inset crop removes residual desk pixels.
4. **Orient (`src/scanner/orient.py`).** Horizontal text lines make the row projection of ink periodic while the column projection stays flat. When the columns are the periodic ones, the page is turned 90°. I also tested an ascender/descender test for upside-down pages and removed it: it flipped upright handwriting and 9 of 140 upright synthetic pages. Upside-down photos therefore need `--rotate 180`, or happen to come out right, as IMG_8617 did.
5. **Enhance (`src/scanner/enhance.py`).** The paper's brightness field is estimated by closing and median-filtering at quarter resolution, then divided out. A Gaussian **adaptive threshold** with a block size proportional to the page size finishes the job. Without the division, every shadow would become a black blotch.
6. **Export (`src/scanner/pdf_export.py`).** Each page is encoded as soon as it is scanned: 1-bit PNG for black-and-white pages, JPEG for grey or colour. `img2pdf` then wraps the pages losslessly into A4, Letter or image-sized pages, so memory stays flat across a 50-photo batch.

## Project structure

```
document-scanner/
├── cli.py                     # Typer CLI: scan · batch · evaluate
├── src/scanner/
│   ├── __init__.py            # public API
│   ├── edges.py               # EdgeDetector, EdgeConfig, EdgeMap
│   ├── geometry.py            # CornerDetector, PerspectiveWarper, order_corners
│   ├── orient.py              # TextOrienter (sideways-page detection)
│   ├── enhance.py             # Enhancer (bw / gray / color / raw)
│   ├── pipeline.py            # DocumentScanner facade, make_preview, iter_images
│   └── pdf_export.py          # PdfExporter (img2pdf)
├── tests/
│   ├── generate_mock_doc.py   # synthetic photo generator with ground-truth corners
│   ├── conftest.py
│   └── test_scanner.py        # 17 unit + end-to-end tests (incl. the CLI)
├── samples/real/              # 7 real iPhone photos (ID card + notebook pages)
├── results/                   # real outputs embedded in this README
├── .github/workflows/tests.yml
├── requirements.txt · pyproject.toml · LICENSE · .gitignore
```

## What I learned

Building a ground-truth generator before tuning turned guesswork into measurement: it showed that my first version found the corners on only 67.5% of photos, and that every fix had to be proven on held-out seeds, because one round of tuning overfit and dropped to 86% on unseen data. It also exposed a hidden nondeterminism bug, k-means++ seeding that made the same photo pass in one run and fail in the next, and the deterministic replacement was simpler as well as correct.

## Built with

- **Python 3.13**
- **OpenCV** (`opencv-python-headless`): Canny, Hough transform, homography, `warpPerspective` and adaptive thresholding
- **NumPy** for vectorised geometry and scoring
- **Typer** + **Rich** for the CLI, progress bars and summary tables
- **img2pdf** + **Pillow** for lossless multi-page PDF export
- **pytest** + **GitHub Actions** for tests and CI

## License

[MIT](LICENSE). The synthetic test documents are procedurally generated and marked SPECIMEN. The real samples are the author's own notebook pages and the back of their student ID card, which shows only the university's printed card rules: no name, photo or ID number.
