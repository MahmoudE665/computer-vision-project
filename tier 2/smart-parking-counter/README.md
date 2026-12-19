# Smart Parking Occupancy Counter

**What / why:** This is a lightweight, CPU-only system that watches a fixed overhead or angled camera and reports, frame by frame, which parking bays are free and which are taken. You draw the bay polygons once, and each bay is then scored by a hybrid of two classical cues. The first is **MOG2 background subtraction**, which spots anything that differs from the empty lot. The second is **Canny edge density**, because cars are full of hard edges and soft shadows aren't. A **sliding-window majority vote** then stops passing shadows and single noisy frames from flipping a bay's state. Every decision goes into a CSV and SQLite time series, and each run ends by writing an occupancy-rate chart. It needs no GPU, no labelled training data and no cloud service, which makes it a good fit for small lots, edge devices, or a baseline to compare a deep-learning detector against.

<p align="center">
  <img src="results/occupancy_frame.png" alt="Annotated detection frame: red = occupied, green = free, with per-bay hybrid scores" width="640"><br>
  <em>Annotated frame at t = 31 s. Red bays are occupied and green bays are free; the number under each bay ID is its hybrid score (≥ 1.0 means occupied). Cars driving the aisle and the cloud shadow drifting over the right-hand bays are correctly ignored.</em>
</p>

<p align="center">
  <img src="results/occupancy_chart.png" alt="Occupancy-rate line chart: detected vs ground truth over 60 seconds" width="820"><br>
  <em>This chart is generated automatically at the end of a run. It plots detected (smoothed) occupancy against the generator's ground truth.</em>
</p>

## Results (measured in the sandbox)

These numbers come from `python run_monitor.py` on the 60 s synthetic clip from `tests/generate_mock_parking.py` (seed 7). The clip is 640×480 at 15 FPS with 10 bays, 25 parking sessions, through-traffic in the aisle, drifting cloud shadows, a flickering tree shadow and sensor noise. Metrics are computed per bay per frame against ground truth, after a 30-frame warm-up (870 frames × 10 bays = 8,700 decisions). The run used a 2-vCPU Intel Xeon cloud VM with no GPU and Python 3.13.

| Metric (hybrid, default `config.yaml`) | Value |
|---|---|
| **Bay classification accuracy** (all frames) | **96.29 %** |
| Steady-state accuracy (excluding ±1 s around real arrivals/departures) | 97.89 % |
| Precision / recall for "occupied" | 0.956 / 0.970 |
| Mean absolute error of the occupied-bay count | 0.36 bays |
| **Runtime: full pipeline** (decode + detect + log + annotate) | **121.1 FPS** |
| Runtime: detector only | 129.8 FPS |

Comparing cues on the same clip shows why the hybrid exists:

| Method (`--method`) | Accuracy | Steady-state |
|---|---|---|
| `mog2` (foreground ratio only) | 83.16 % | 84.42 % |
| `edge` (edge density only) | 94.97 % | 96.04 % |
| **`hybrid`** | **96.29 %** | **97.89 %** |

Smoothing has a measurable cost and benefit. Without the majority vote, raw per-frame decisions changed bay states **102** times. With the vote they changed **59** times, against **40** real arrivals and departures. The cost is a few frames of lag at real transitions, which is why raw accuracy (97.16 %) sits slightly above smoothed accuracy (96.29 %). The weakest bay is **A5 at 82.9 %**: the generator deliberately puts a flickering, hard-edged tree shadow there, and that is still the hardest case. Full numbers, including per-bay accuracy, are in [`results/metrics.json`](results/metrics.json).

> These are results on synthetic footage built to stress shadows and flicker. Real cameras bring rain, night, glare and occlusion, so re-tune the thresholds in `config.yaml` for your own feed.

## How to run

```bash
pip install -r requirements.txt
python tests/generate_mock_parking.py      # writes data/mock_parking.mp4, config/bays.json, data/mock_ground_truth.csv
python run_monitor.py                      # results/occupancy_frame.png, results/occupancy_chart.png, logs/occupancy.{csv,db}
pytest                                     # 29 tests, ~10 s
```

To use your own camera, set `input.video` (a file path or a camera index) in `config.yaml`, set `ground_truth: null`, and run `python run_monitor.py --calibrate` to click out the bay polygons. Calibration needs the GUI build `opencv-python` instead of `-headless`.

## How it works

```
video frame ─► Gaussian blur ─┬─► MOG2 (shadows → 127, ignored) ─► foreground ratio per bay ─┐
                              └─► Canny ─► edge density − empty-bay baseline per bay ────────┤
                                                                                             ▼
          score = w·fg/fg_thr + (1−w)·edge/edge_thr  ─►  score ≥ 1 ?  ─►  majority vote over last N frames
                                                                                             │
                                          CSV + SQLite time series ◄─────────────────────────┤
                                          annotated frame / video  ◄─────────────────────────┤
                                          occupancy-rate chart PNG ◄── end of run ───────────┘
```

* **Selective background learning:** after warm-up, MOG2 keeps learning everywhere except inside bays currently classified as occupied, where it is fed its own background estimate instead. Parked cars therefore never fade into the background, while free asphalt keeps adapting. Without this, a cloud shadow that happened to be present during warm-up got baked into the model and showed up as "foreground" once the sun came back.
* **Edge baseline:** each bay records its empty-asphalt edge density during warm-up. That baseline also drops immediately whenever the bay looks smoother than expected, which recovers when a car was parked during warm-up.

## Repository layout

```
parking/
  calibration.py   Bay dataclass, JSON polygon load/save, masks, overlay drawing, interactive editor
  detector.py      DetectorConfig, MOG2 + Canny hybrid OccupancyDetector, TemporalSmoother
  logger.py        OccupancyLogger (CSV + SQLite), log readers, Matplotlib chart generator
run_monitor.py     CLI: run the pipeline from config.yaml, evaluate vs ground truth, write results
config.yaml        All tunables (paths, thresholds, smoothing window, outputs)
config/bays.json   Bay polygons for the synthetic lot (regenerated by the generator)
tests/
  generate_mock_parking.py   Synthetic angled-camera lot: arrivals, departures, shadows, flicker, ground truth
  test_*.py                  Unit tests (calibration, detector, logger) and end-to-end pipeline tests
results/           Committed outputs of the verified run (frame, chart, metrics.json)
```

## What I learned

Neither cue works alone: MOG2 trips on any lighting it didn't see during warm-up and edge density misses dark, featureless cars, so blending the two normalised cues and freezing the background inside occupied bays did more for accuracy than any single-cue threshold tuning. Temporal smoothing turned out to be a measurable trade-off rather than a free win, cutting spurious state changes by ~42 % at the cost of ~0.9 points of accuracy lost to lag at real arrivals.

## Built with

* [Python 3.13](https://www.python.org/)
* [OpenCV 5](https://opencv.org/) (MOG2, Canny, perspective warps, drawing, video I/O)
* [NumPy](https://numpy.org/)
* [Matplotlib](https://matplotlib.org/) (occupancy chart)
* [PyYAML](https://pyyaml.org/) (configuration)
* [SQLite](https://www.sqlite.org/) via Python's `sqlite3`, plus `csv` (time-series logging)
* [pytest](https://pytest.org/) (test suite)

## License

[MIT](LICENSE)
