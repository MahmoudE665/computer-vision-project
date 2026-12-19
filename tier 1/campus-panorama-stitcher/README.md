# N-Image Landmark & Campus Panorama Stitcher

**What / why:** This is a Python + OpenCV stitcher that takes three or more overlapping photos of a landmark or campus skyline, in **any order**, and merges them into one seamless panorama. Most tutorial stitchers glue two images together with SIFT and expect you to pass them left to right. This one matches **every** pair with binary **AKAZE or ORB** features, checks each match with RANSAC homographies, and builds a weighted *match graph*. A maximum spanning tree of that graph gives the left-to-right order and the best reference frame. Each image is then inverse-warped onto a shared canvas and blended with feathering or Burt–Adelson multi-band blending. For every adjacent pair it also saves an inlier/outlier drawing, so you can see what RANSAC kept and what it threw away.

## Results (measured in the sandbox run)

Input: 4 synthetic 800×600 views with ~40% horizontal overlap, cut from a textured campus canvas by `tests/generate_mock_panoramas.py`. Each view has its own small perspective tilt, an exposure gain between 0.85 and 1.15, sensor noise and vignetting. The filenames are **shuffled**: alphabetical order is `a, b, c, d`, but the true spatial order is `a → c → b → d`.

### Stitched panorama — `results/panorama_output.png`

![Stitched campus panorama](results/panorama_output.png)

### RANSAC inlier diagnostic — `results/inlier_matches.png`

Green = RANSAC inliers, red = ratio-test matches that RANSAC rejected. There is one panel per adjacent pair, and per-pair PNGs are also written to `results/pairs/`.

![Inlier match diagnostic](results/inlier_matches.png)

### Measured numbers

| | AKAZE (default) | ORB |
|---|---|---|
| Detected order | `a → c → b → d` ✅ | `a → c → b → d` ✅ |
| Reference image (tree centre) | `campus_view_c` | `campus_view_c` |
| Keypoints / image | 1066 – 1514 | 4000 (cap) |
| Inlier ratio `a → c` | **412 / 460 = 89.6%** | 559 / 750 = 74.5% |
| Inlier ratio `c → b` | **231 / 271 = 85.2%** | 240 / 429 = 55.9% |
| Inlier ratio `b → d` | **204 / 236 = 86.4%** | 544 / 719 = 75.7% |
| Mean adjacent inlier ratio | **87.1%** | 68.7% |
| Final panorama resolution | **2261 × 650 px** | 2264 × 652 px |
| Homography error vs. ground truth (mean over a 16×12 grid) | 0.38 – 1.05 px | 0.45 – 1.05 px |

The inlier ratio is RANSAC inliers ÷ ratio-test matches (Lowe ratio 0.75, reprojection threshold 4 px). The pairs that don't overlap (`a–b`, `a–d`, `c–d`) kept only 6–15 inliers (13–23%) and were correctly left out of the graph. The full JSON reports are in [`results/metrics.json`](results/metrics.json) and [`results/metrics_orb.json`](results/metrics_orb.json). The whole AKAZE + multi-band run takes about 1 s on 2 CPU cores.

## Real-world test: three handheld night shots of apartment blocks

These are three 1200×1600 phone photos taken at dusk, numbered so that their filename order (`photo_1, photo_2, photo_3`) does **not** match their spatial order. The raw photos are not in the repo (`.gitignore` excludes `*.jpg`); only the outputs are.

![Real-world panorama from three night photos](results/real_panorama.png)

![Real-world inlier diagnostic](results/real_inlier_matches.png)

| | AKAZE (default) | ORB |
|---|---|---|
| Detected order | `photo_2 → photo_3 → photo_1` ✅ | `photo_2 → photo_3 → photo_1` ✅ |
| Reference image | `photo_3` (middle) | `photo_3` |
| Keypoints / image (at 0.6 MP working size) | 948 – 985 | ~4000 (cap) |
| Inlier ratio `photo_2 → photo_3` | **366 / 393 = 93.1%** | 679 / 817 = 83.1% |
| Inlier ratio `photo_3 → photo_1` | **236 / 278 = 84.9%** | 288 / 555 = 51.9% |
| Mean adjacent inlier ratio | **89.0%** | 67.5% |
| Final panorama resolution | **2375 × 1906 px** | 2389 × 1920 px |

The pair at the ends (`photo_1 ↔ photo_2`) shares only a thin strip. With AKAZE it still passed the check (81/141 inliers, 57%), but the maximum spanning tree ignored that weaker link in favour of the two strong ones. ORB rejected it outright (107/367, 29%). The red lines in the diagnostic are mostly the repeating white balustrades: identical posts fool the ratio test, and RANSAC is what throws them out. The whole run took about 1.3 s ([`results/metrics_real.json`](results/metrics_real.json)).

Reproduce with your own photos: `python app.py path/to/photos -o results/real_panorama.png --diagnostics results/real_inlier_matches.png --metrics results/metrics_real.json`

## How to run

```bash
pip install -r requirements.txt                              # Python 3.10+; tested on 3.13
python tests/generate_mock_panoramas.py --out data/mock      # 4 shuffled views, 40% overlap
python app.py data/mock -o results/panorama_output.png       # stitch + results/inlier_matches.png
python app.py my_photos/ --features orb --blend feather      # your own photos, any order
python -m pytest                                             # 32 tests
```

Useful flags: `--ratio`, `--ransac-thresh`, `--min-inliers`, `--bands`, `--no-gain`, `--work-mp` (megapixels used for matching; homographies are scaled back up to full resolution), `--pair-dir`, `--metrics` and `-v`. Run `python app.py -h` for the full list.

## How it works

```
images (any order)
   │  stitcher/features.py     AKAZE | ORB  →  Hamming k-NN + Lowe ratio test  →  RANSAC homography
   ▼
all N·(N−1)/2 pairs
   │  stitcher/graph_order.py  edge if inliers > 8 + 0.3·matches and the warp is plausible
   │                           → maximum spanning tree (Kruskal) → reference = tree centre
   │                           → compose homographies along tree paths → order by projected centres
   ▼
global homographies
   │  stitcher/blender.py      canvas bounds → inverse warp (H⁻¹ per canvas pixel + cv2.remap)
   │                           → exposure gain compensation → feather | multi-band blend
   ▼
panorama + stitcher/diagnostics.py (inlier/outlier drawings) + metrics.json
```

| Module | Responsibility |
|---|---|
| `stitcher/features.py` | Detector factory (works with both OpenCV 4 and 5 namespaces), ratio-test matching, RANSAC, `PairMatch` |
| `stitcher/graph_order.py` | Pairwise verification, maximum spanning tree, reference selection, homography chaining, ordering, dropping unrelated images |
| `stitcher/blender.py` | Canvas sizing, strip-wise inverse warping, gain compensation, feather and multi-band (with push-pull hole filling) |
| `stitcher/diagnostics.py` | Per-pair and stacked inlier diagnostic images |
| `stitcher/pipeline.py` | `StitchConfig` → `stitch_images()` → `StitchResult` with metrics |
| `app.py` | argparse CLI with standard `logging` |
| `tests/` | Mock scene generator, unit tests and end-to-end tests (recovering the order from shuffled views, checking homographies against ground truth, CLI outputs) |

**Limits:** the model is planar (homography only), so very wide real-world sweeps beyond ~120° will stretch at the edges. Cylindrical or spherical projection and bundle adjustment would be the next steps.

## What I learned

The ordering graph turned out to be more valuable than the choice of detector. Requiring both an inlier floor and a plausible warp cleanly separated true neighbours (85–90% inliers with AKAZE) from accidental matches (13–23%), and choosing the tree centre as the reference cut the longest homography chain from 3 hops to 2, which reduced drift. Multi-band blending only became seamless after I filled each image's out-of-footprint pixels before building the pyramids, because otherwise the zeros outside the footprint leaked into the coarse levels as dark halos along every seam.

## Built with

- [Python 3.13](https://www.python.org/)
- [OpenCV 5.0 (contrib, headless)](https://opencv.org/): AKAZE/ORB, RANSAC `findHomography`, `remap`, image pyramids
- [NumPy 2.5](https://numpy.org/)
- [pytest 9.1](https://pytest.org/)

## License

[MIT](LICENSE)
