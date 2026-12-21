# Cairo Junction Vehicle Counter & Classifier

**What and why:** This project takes video from one fixed traffic camera, finds moving vehicles with MOG2 background subtraction, follows them with a centroid tracker, classifies each as car, bus, truck or motorcycle with a ResNet18, counts them as they cross a virtual line and estimates their speed from a road-plane calibration. It aims to give a junction study per-class counts from an ordinary camera without a large detection model, using parts simple enough to inspect when something goes wrong. It has been tested only on synthetic video, not on Cairo footage.

## Results: synthetic video only

> A flat, top-down, computer-drawn scene with constant speeds and no occlusion. These numbers check that the code works. They **do not** predict accuracy at a real junction.
>
> ImageNet weights could not be downloaded in the test environment, so the ResNet18 was **trained from random initialisation** on drawn crops. This is not transfer learning.

![Annotated frame with tracked vehicles, counting line and tallies](results/traffic_output.png)

![Counted vehicles per class compared with ground truth](results/class_counts.png)

One 640×480, 30 FPS video of 647 frames:

| Class | Counted | True |
|---|---|---|
| Car | 8 | 8 |
| Bus | 8 | 8 |
| Truck | 8 | 8 |
| Motorcycle | 8 | 8 |
| **Total** | **32** (16 each direction) | **32** |

| Measure | Value |
|---|---|
| Missed / extra counts | 0 / 0 |
| Correct class | 32 of 32 |
| Estimated speed, min / median / max | 31.1 / 36.3 / 55.3 km/h |
| Speed error against truth, mean / max | 0.64 / 0.79 km/h |
| Processing speed | 96.7 FPS on 2 CPU cores |

Processing speed covers decoding, detection, tracking, classification and drawing, without writing an output video. It varies between runs and machines. Speed error is this low because the calibration is exact by construction.

**Tuning history:** the first run counted 34 vehicles. MOG2's default background ratio (0.9) absorbed repeated red paint into the background, splitting two red buses. Lowering it to 0.6 fixed this. Because that was chosen on the video above, five further videos with other random seeds were then run: all 160 vehicles were counted and classified correctly, with no extras. They come from the same generator, so this is not evidence about real footage.

Raw output: [summary.json](results/summary.json) and [events.csv](results/events.csv).

## How to run

```bash
pip install -r requirements.txt
python tests/generate_mock_traffic.py --out data/mock
python train_classifier.py --data-dir data/mock/crops
python main.py --video data/mock/traffic.mp4 --calibration data/mock/calibration.json --line 0 260 640 260 --ground-truth data/mock/ground_truth.json
```

With internet access, training loads ImageNet weights and trains only the final layer, so classifier results may differ. Add `--no-pretrained` to repeat the setup used here. The pinned `torch` from PyPI includes GPU libraries on Linux; see [pytorch.org](https://pytorch.org/get-started/locally/) for the smaller CPU-only build.

## Using your own footage

1. **Harvest crops.** Run `python main.py --video junction.mp4 --line X1 Y1 X2 Y2 --save-crops data/crops_raw`. Without a trained model, vehicles are reported as `unclassified`. Use a new folder per video, as file names repeat.
2. **Label and train.** Sort the crops into `car/`, `bus/`, `truck/` and `motorcycle/` folders, then run `train_classifier.py` on their parent folder. The script splits images at random, so near-identical views of one vehicle can reach both sides; keep a separate recording to measure real accuracy.
3. **Calibrate.** Measure four points on the road surface (no three in a line) and save:

```json
{"pixel_points": [[210, 300], [430, 300], [600, 470], [40, 470]],
 "meter_points": [[0, 0], [7, 0], [7, 12], [0, 12]]}
```

Those values are placeholders. Pass your file with `--calibration`.

4. **Adjust** `--min-area`, `--max-distance` and `--warmup` for your resolution and view.

Traffic footage can show faces and number plates. Check what you are allowed to record, keep and share.

## Limitations

- Stopped or crawling vehicles fade into the background, so congestion will cause missed counts.
- Vehicles that overlap in the image merge into one blob.
- Shadows, headlights, rain and camera shake can create false detections.
- Microbuses, tuk-tuks, carts and other vehicles common in Cairo have no class of their own and will be forced into one of the four.
- Speeds are rough estimates and must not be used for enforcement.

## Tests

```bash
pytest
```

## Layout

```
traffic/bg_subtractor.py   MOG2, morphology, centroid tracker
traffic/classifier.py      ResNet18 model and inference
traffic/counter.py         line crossing and tallies
traffic/speed.py           calibration matrix and speed
traffic/pipeline.py        connects the stages and annotates frames
train_classifier.py        classifier training
main.py                    command-line interface and reports
tests/                     pytest suite and synthetic video generator
results/                   outputs from the synthetic run
```

## What I learned

Background subtraction depends on assumptions about how often the road is visible, and a default that suits a quiet scene split long vehicles in a busy lane. Checking counts against known ground truth exposed this, since the class tallies alone would have looked plausible on real footage.

## Built with

Python, PyTorch, torchvision (ResNet18), OpenCV, NumPy, SciPy, Matplotlib and pytest.

## License

[MIT](LICENSE)
