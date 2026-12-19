# Ring-Road Lane & Vehicle-Edge Detector

A classical, auditable computer-vision pipeline that finds the ego lane in dashcam footage, smooths it across frames, warns when the car drifts out of the lane, and flags vertical "vehicle-edge" structure ahead. Ring-road and highway driving is mostly straight, multi-lane and fast, so a transparent pipeline (grayscale → Gaussian blur → Canny → trapezoidal ROI → HoughLinesP → slope-based left/right split → EMA smoothing) gets you a long way. Every stage is a small pure function with no hidden state and no learned weights, which makes each decision inspectable frame by frame. That suits a baseline, a teaching tool, or a sanity check next to a deep model. Each run also writes a per-frame CSV, so every number below can be traced back to individual frames.

![Day vs night comparison](results/day_night_comparison.png)

![Annotated output frames: day vehicle-edge detection, day departure warning, night departure warning, night steady tracking](results/annotated_examples.png)

## Measured results (sandbox run)

These numbers come from `python run_video.py evaluate` on the two synthetic 300-frame clips (960×540, 25 fps) that `tests/generate_mock_video.py` produces. The clips come with analytic ground truth. The machine was a 2-core Intel Xeon @ 2.10 GHz with no GPU. FPS counts the pipeline only, including drawing the overlay, and leaves out video decoding and encoding.

| Clip  | Frames | Both lanes % | Left % | Right % | Locked % | Raw jitter px/f | EMA jitter px/f | Ctr MAE px | LDW % | Veh recall % | Veh false % |   FPS |
|-------|--------|--------------|--------|---------|----------|-----------------|-----------------|------------|-------|--------------|-------------|-------|
| day   |    300 |       100.0% | 100.0% |  100.0% |   100.0% |            3.83 |            2.06 |        7.3 | 31.3% |        90.3% |        1.1% | 247.1 |
| night |    300 |        55.0% |  56.3% |   59.3% |   100.0% |            3.01 |            1.93 |       11.0 | 31.7% |         0.0% |        0.0% | 276.4 |

* **Frame-detection rate:** both lanes were found in the raw Hough output in **100%** of day frames and **55.0%** of night frames. With EMA coasting (up to 15 missed frames), a lane lock was kept in 100% of frames for both clips.
* **Accuracy:** the lane-centre error against ground truth was **7.3 px** by day and **11.0 px** at night, at a lane width of about 540 px at the evaluation row.
* **Smoothing:** the EMA (α = 0.25) cut day centre jitter from 3.83 to 2.06 px/frame. Night jitter looks lower only because the tracker coasts (holds still) on frames with no detection. The staircase pattern in the night trace and the higher error show what that costs.
* **Speed:** **247 FPS** by day and **276 FPS** at night. The darker clip produces fewer edges and fewer Hough segments, so it runs faster.
* **Vehicle edges:** by day, the lead car was flagged in 90.3% of the frames where it is present, with 1.1% false alarms. At night it was never flagged, because only the headlight-lit road is visible and the car body falls into darkness.

Per-frame logs are in `results/day_frames.csv` and `results/night_frames.csv`. Machine-readable totals are in `results/summary.json`.

## How to run

```bash
pip install -r requirements.txt
python tests/generate_mock_video.py --out-dir data --frames 300
python run_video.py evaluate --day data/day.mp4 --night data/night.mp4 --out-dir results
python run_video.py process data/day.mp4 -o results/day_annotated.mp4 --csv results/day.csv
python -m pytest
```

You can tune the pipeline from the command line with `--alpha`, `--canny-low`, `--canny-high`, `--departure` and `--max-frames`. Run `python run_video.py process --help` to see all options.

## Repository layout

```
pipeline/preprocess.py   grayscale, Gaussian blur, Canny, trapezoidal ROI mask
pipeline/lanes.py        HoughLinesP, slope split, line fit, EMA tracker, departure warning,
                         vehicle-edge density, overlay drawing, process_frame()
pipeline/metrics.py      detection rates, jitter, MAE, summary table, comparison chart
run_video.py             click CLI with the `process` and `evaluate` commands
tests/generate_mock_video.py   synthetic day/night ring-road clips + ground-truth JSON
tests/test_*.py          27 pytest tests (unit tests plus end-to-end CLI tests)
results/                 charts, annotated frames, CSV logs from the sandbox run
```

### Design notes

* **Strictly functional, no classes.** Tracker state is a plain `dict` that `process_frame` passes in and returns as a new value. That makes every frame reproducible from the previous frame's state.
* **`x = m·y + b` line form.** Lane markings are close to vertical in the image, so fitting x as a function of y avoids the infinite-slope problem.
* **Left/right split** uses the sign of the slope *and* which half of the frame the segment sits in. This rejects stray edges such as tail-light bars.
* **Departure warning:** `offset = camera_centre − lane_centre` is measured at the bottom ROI row and normalised by lane width. The warning fires when |offset| / width > 0.15.
* **Vehicle edges:** a 1×5 vertical morphological opening on the Canny map inside a shrunk ego-lane polygon (extended upwards) keeps car pillars and light housings. It drops the horizontal edges that overpass shadows produce.

### Limitations

The clips are synthetic, so treat the absolute numbers as a controlled benchmark rather than a promise about real roads. The straight-line model drifts on tight curves. The default fixed Canny thresholds are tuned for daylight contrast. The vehicle cue is a heuristic, not a detector.

## What I learned

Temporal smoothing can hide failure as well as noise: the night clip held 100% lane lock with even lower jitter than day while its raw detections sat at 55% and its ground-truth error was 50% higher, so a stability metric always needs an accuracy metric beside it. The night bottleneck was contrast rather than geometry (fixed Canny thresholds lost the distant, unlit dashes), which makes adaptive thresholds or CLAHE the obvious next step.

## Built with

* Python 3.13
* OpenCV 5.0 for Canny, HoughLinesP, morphology and video I/O
* NumPy 2.5
* click 8.5 for the CLI
* Matplotlib 3.11 for the charts
* pytest 9.1 for the tests

## License

MIT. See [LICENSE](LICENSE).
