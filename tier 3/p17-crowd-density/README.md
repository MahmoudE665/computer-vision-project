# Hajj/Umrah Crowd Density Estimator

CSE381 Computer Vision, Project 17 (Tier 3). The pipeline:

1. **Estimate a density map** from an elevated camera.
2. **Turn people per pixel into people per square metre** with the camera's height and tilt.
3. **Colour every 3 m × 3 m zone** of the plaza SAFE / CAUTION / OVERCROWDED.
4. **Watch the density over time** and raise the alarm on the **rate of increase** (the brief's stretch goal), so
   a queue building up at a gate is flagged before it becomes dangerous.

Around it are **73 measured training runs**. They vary:
- the **learning rate × optimizer**;
- **the model** (four pretrained backbones, a CNN trained from scratch, two classical baselines);
- the ground-truth kernel;
- the density scale factor;
- the loss, schedule and decoder width;
- fine-tuning.

This is the "creativity" part of the brief.

![density and safety levels on four test images](docs/examples.jpg)

*Coursework. Not a certified crowd-safety system: real deployments need site-specific calibration, validation on
real footage and human oversight.*

## Data: synthetic crowds, plus a real-data notebook

The public crowd datasets (ShanghaiTech, UCF-QNRF, JHU-Crowd, Mall) are hosted on Dropbox, Baidu, Kaggle and
university servers. The machine this was built on could not reach any of them, so it works in two layers.

**Everything here was trained and measured on synthetic crowds rendered by `make_dataset.py`.**
- Each image has a random elevated camera:
  - 7–18 m high, tilted 35–65°, field of view 50–75°;
  - over white marble with grey joints (like the Haram courtyards), beige stone or asphalt;
  - with a building wall at the far end, pillars, barriers and lamp posts.
- The crowd's density varies smoothly over the plaza, from 0.15 to 5 people per m² on average with dense clusters.
- Pilgrims wear white ihram, black or coloured abayas, with hair, caps or hijabs. Every person casts a shadow, and
  near people hide far ones.
- A head is annotated when at least a quarter of it is visible (as in the public datasets), and the exact camera
  is stored with each image.

| Split | Images | Annotated heads per image | Purpose |
|---|---|---|---|
| train | 400 | 0 – 4 018 (mean 331) | training |
| val | 80 | 0 – 2 794 (mean 258) | choosing the LR, best epoch, the exported model |
| test | 120 | 0 – 4 096 (mean 309) | every number below |
| **new site** | 80 | 0 – 2 428 (mean 504) | an **unseen floor** (pavers) seen from **higher, steeper cameras** (18–26 m, 55–75°): how well does a model trained elsewhere transfer? |

**The gate-queue video** (`samples/video/gate_queue.mp4`):
- 90 s at 2 frames per second, from a camera 10 m high.
- People walk towards a gate that lets through only 1.6 people a second while the arrival rate ramps up from
  0.4 to 6 a second, so a queue builds in front of it.
- The walking speed falls with the local density (Weidmann's speed-density relation).

**Real data runs in the notebook.** `notebooks/P17_crowd_colab.ipynb` (Colab or Kaggle GPU, no Google Drive needed):
- downloads ShanghaiTech from Kaggle;
- trains the same model with the same LR sweep on Part B (`tools/train_shanghaitech.py`);
- also tries pre-training on the synthetic crowds and fine-tuning on the real photos.

For comparison, published Part B MAEs are 26.4 (MCNN, 2016) and 10.6 (CSRNet, 2018). The synthetic numbers below
compare methods with each other; they are not a claim about real Hajj footage.

## Headline (synthetic test set)

| Question | Answer (measured) |
|---|---|
| How accurate? | Exported model (MobileNetV3, Adam 3e-3): **MAE 18.6 people per image** (the test images hold 309 on average). The most accurate model, EfficientNet-B0, reaches **MAE 14.2**, RMSE 28.4. |
| Learning rate | It matters more than the optimizer. At LR 0.1 every optimizer diverges (MAE 128–304); at 1e-4 every one underfits (63–72). The best is **3e-3 for Adam (19.1) and SGD (22.3)**. |
| Model change | Pretrained backbones: MAE 14–22. **The same decoder on a CNN trained from scratch: 41.1.** Classical baselines: 83–114. |
| A new site | ResNet-50 and EfficientNet-B0 transfer best (new-site MAE **31.6 and 35.3**). The classical texture regression with perspective features breaks completely there (438). |
| Safety levels | **97.4–97.8 %** of 3 m zones get the right level with any pretrained CNN, and **no CNN called a truly overcrowded zone SAFE**. The weak point: the densest zones are underestimated, so most of the 15 overcrowded test zones come out as CAUTION. |
| Rate alarm | On the gate-queue video the alarm (density rising fast) fires at **47.5 s**. The ground truth first crosses 4 people/m² at **73.5 s**, so the warning comes **26 s ahead**. The count error over the clip is 7.2 people. |

## Quick start

```bash
pip install -r requirements.txt

# the 6 sample images (each with its camera file) -> density, zones, levels
python estimate_density.py samples/images --model samples/best_model_local.pt -o out

# the gate-queue video -> monitored video, timeline CSV and plot, first alarm vs ground truth
python estimate_density.py samples/video/gate_queue.mp4 --camera samples/video/camera.json \
    --model samples/best_model_local.pt --capture-fps 2 --truth samples/video/gate_queue_truth.npz -o out

python -m pytest -q tests             # 15 tests, random weights, about 20 s
```

**Your own photo or video.**
- Without calibration you get the count and a heat map.
- For people/m², the levels and the alarm, describe the camera once:
  `python tools/make_camera.py --size 1920 1080 --hfov 70 --height 12 --tilt 40 -o camera.json`
  (a phone's inclinometer app gives the tilt), then pass `--camera camera.json`.
- The levels can be changed with `--levels 2 4`.
- The bundled model was trained on synthetic crowds; for real footage, train on ShanghaiTech with the notebook
  first.

Everything from scratch (about 1.5 h on a laptop CPU, about 20 min on a T4):

```bash
python make_dataset.py --out data/synth --video-out samples/video      # ~2 min
python run_experiments.py --data data/synth --groups all --export        # resumable
python report.py --runs runs --out docs
```

## Pipeline

1. **Density map (Weeks 12/14).**
   - A pretrained ImageNet backbone (timm) gives feature maps at 1/8 and 1/16 of the image.
   - A small decoder fuses them and outputs, for every 8 × 8 pixel cell, how many heads it holds:
     1 × 1 reductions, upsampling, then dilated 3 × 3 convolutions (CSRNet's idea at 1/300 of its size,
     56 000 weights).
   - Training targets: each annotated head becomes a Gaussian that sums to 1, summed per cell, ×100.
   - Most runs train only the decoder on frozen backbone features. The features are cached once, so a run takes
     about 40 s on a CPU. The decoder learns on random 256 × 256 crops for 25 epochs with a cosine schedule, and
     the best epoch on validation is kept.
2. **People per square metre.**
   - With the camera (height, tilt, focal length), each 8 × 8 cell is mapped onto the plane of the heads
     (1.6 m above the ground), not the floor, because the head is what the camera sees.
   - A homography's Jacobian gives the cell's area in m².
   - Cells are pooled into 3 m × 3 m zones; zones less than half visible are ignored.
3. **Levels.**
   - **SAFE** below 2 people/m², **CAUTION** from 2, **OVERCROWDED** from 4 (adjustable).
   - Crowd-safety practice puts the point where a crowd's flow peaks and then slows at roughly 2–3 people/m²
     (G. K. Still, *Crowd dynamics*).
   - Zones are drawn in the status colours with their density written on them, plus a status panel and a legend,
     so the level is never shown by colour alone.
4. **Rate of increase (the stretch goal).**
   - Every zone's density is smoothed over time (exponential moving average, 6 s), and its trend is the
     least-squares slope over the last 20 s.
   - **RISING**: a zone gains more than 0.6 people/m² per minute.
   - **EARLY WARNING**: at the current trend, a zone will be OVERCROWDED within 90 s.
   - Both only look at zones that already hold at least 1 person/m². In a nearly empty zone, one person walking in
     is a large relative jump but no danger, and without this rule the alarm fired at 6.5 s on noise.

## Experiments

Every run is scored on the same 120 test images and the 80 new-site images:
- **MAE / RMSE** of the count;
- **GAME(3)**: the count errors of 64 cells added up, which also punishes density in the wrong place;
- **zone safety levels**: 8 757 test zones (8 039 SAFE, 703 CAUTION, 15 OVERCROWDED).

All runs are in `runs/results.jsonl`; `docs/RESULTS.md` has every table.

| Group | Runs | What changes |
|---|---|---|
| `lr_sweep` | 42 | 7 learning rates (0.1 → 1e-4) × SGD (momentum 0.9) / Adam / AdamW × 2 seeds, frozen MobileNetV3 |
| `classical` | 3 | LoG blob counting; texture regression; texture regression + perspective features |
| `backbones` | 9 | MobileNetV3-L, EfficientNet-B0, ResNet18-D, ResNet-50 (LR 1e-3 / 3e-3, picked on validation) + a 0.5 M-parameter CNN trained from scratch |
| `kernels` | 5 | ground-truth blobs: fixed σ = 2 / 4 / 8 px, geometry-adaptive (k-NN, MCNN), perspective (σ from the camera's head size) |
| `target_scale` | 6 | density × 1 / 100 / 1000, with SGD and Adam |
| `loss_schedule` | 6 | MSE, MSE + count, L1; constant, cosine, warm-up + cosine; decoder width 32 vs 64 |
| `finetune` | 2 | frozen backbone vs the last third fine-tuned end to end |

### 1. Learning rate × optimizer (frozen MobileNetV3, 25 epochs; test MAE, mean of 2 seeds)

| Optimizer | 0.1 | 0.03 | 0.01 | 3e-3 | 1e-3 | 3e-4 | 1e-4 |
|---|---|---|---|---|---|---|---|
| SGD | 304.1 | 37.3 | 23.4 | **22.3** | 29.8 | 47.9 | 72.1 |
| Adam | 169.8 | 22.8 | 20.6 | **19.1** | 21.9 | 40.6 | 62.6 |
| AdamW | 127.6 | 21.1 | 20.6 | **19.3** | 22.2 | 40.5 | 62.6 |

![LR sweep](docs/lr_sweep.png)

- **There is a wide good valley (3e-3 to 3e-2 for Adam) with cliffs on both sides.** At 0.1 the training explodes
  (best epoch 1–9); at 1e-4 it is still learning after 25 epochs.
- **SGD's valley is narrower** and its best is 3 people worse.
- **AdamW only helps at the cliff edge** (0.1: 128 vs 170).

![training curves](docs/training_curves.png)

### 2. Models (best LR on validation; MAE in people per image)

| Model | Test MAE | RMSE | GAME(3) | New-site MAE | Zone levels right |
|---|---|---|---|---|---|
| LoG blob counting | 99.4 | 273.1 | 135.9 | 171.5 | 93.8 % |
| texture regression (edges, LBP, colour) | 114.4 | 195.6 | 171.8 | 179.0 | 93.9 % |
| texture + perspective features | 83.2 | 144.8 | 122.7 | **438.5** | 96.0 % |
| CNN from scratch (0.5 M weights) | 41.1 | 136.4 | 68.2 | 78.6 | 96.5 % |
| MobileNetV3-L (exported) | 18.6 | 46.4 | 49.1 | 56.5 | 97.8 % |
| **EfficientNet-B0** | **14.2** | **28.4** | **45.6** | 35.3 | 97.7 % |
| ResNet18-D | 22.1 | 47.3 | 56.7 | 68.5 | 97.2 % |
| ResNet-50 | 16.9 | 49.7 | 45.7 | **31.6** | 97.8 % |

![models](docs/models.png)

**Transfer learning is the biggest single gain.**
- The same decoder on random-initialised layers needs 12 epochs end to end (13 min) and still has twice the error
  of a frozen ImageNet backbone with 25 cheap decoder epochs.

**Perspective features help the classical regression on familiar cameras but wreck it on new ones.**
- Its features include the expected head size, and the new site's higher cameras put that size outside anything
  seen in training. Linear regression extrapolates badly.
- The CNNs learn the size from the image and degrade gracefully.

**Validation chose ResNet-50; on test EfficientNet-B0 is slightly better.**
- The bundled model is MobileNetV3 because it is the smallest and fastest on a laptop: 3 M weights, 6 MB in half
  precision.
- Its new-site error (56.5) is the price.

### 3. Ground-truth kernel (Adam 1e-3)

| Kernel | Test MAE | RMSE | GAME(3) | New-site MAE | Overcrowded zones caught (of 15) |
|---|---|---|---|---|---|
| fixed σ = 2 px | 20.9 | 56.6 | 50.2 | 70.8 | 8 |
| fixed σ = 4 px | 21.3 | 61.2 | 49.4 | 56.8 | 2 |
| fixed σ = 8 px | 22.1 | 62.8 | 52.4 | 59.9 | 2 |
| geometry-adaptive | **20.1** | 58.7 | 52.6 | **47.3** | 5 |
| perspective | 22.3 | **54.3** | 50.1 | 80.8 | **9** |

![kernels](docs/kernels.png)

- **The kernel barely changes the count** (20–22).
- **It does change the safety result.**
  - Wide blobs smear a dense cluster over its neighbours, so the peak zone reads lower and is called CAUTION.
  - Narrow (σ = 2) and perspective-sized blobs keep the peaks sharp and catch 8–9 of the 15 overcrowded zones.
  - For a safety system that matters more than 1 person of MAE.

### 4. Density scale factor × optimizer

| Scale | SGD (LR 1e-3) | Adam (LR 1e-3) |
|---|---|---|
| × 1 | 87.2 | 26.5 |
| × 100 | **30.8** | **20.1** |
| × 1000 | 36.2 | 32.1 |

![scale](docs/target_scale.png)

**SGD.** A density of 0.01 head per cell makes tiny gradients: with SGD, ×1 is like a learning rate 10 000× too
small.

**Adam** rescales its steps itself but still prefers ×100:
- at ×1 the last layer's initial outputs are already too large compared with the targets;
- at ×1000 the 10-unit gradient clipping bites.

### 5. Loss, schedule, decoder width (Adam 1e-3)

| Run | Test MAE | RMSE | New-site MAE | Overcrowded caught |
|---|---|---|---|---|
| MSE, cosine (reference) | **20.1** | 58.7 | 47.3 | 5 |
| MSE + 0.01 × count error | 20.7 | 66.7 | 40.3 | 5 |
| L1 | 24.0 | 69.4 | **29.2** | 2 |
| constant LR | 21.3 | 57.7 | 38.9 | 2 |
| warm-up + cosine | 20.9 | 59.0 | 45.4 | 4 |
| decoder width 64 (4× the weights) | 21.4 | **50.9** | 48.0 | **11** |

- **L1 transfers best to the new site but is worse at home.**
- **The wider decoder catches 11 of 15 overcrowded zones** for the same MAE: more capacity for the dense end.

### 6. Fine-tuning

| Run | Test MAE | New-site MAE |
|---|---|---|
| frozen backbone, 25 decoder epochs on cached features | **20.1** | 47.3 |
| last third fine-tuned, 8 end-to-end epochs (backbone LR 1e-4) | 43.7 | **35.8** |

- **With only 8 epochs (the CPU budget), fine-tuning has not caught up at home,** but it already transfers better
  to the new site.
- On a GPU (the notebook) it can run long enough to settle the question.

### 7. Safety levels and the alarm

Zones of the 120 test images, true level (rows) against the level from the run chosen on validation (ResNet-50):

| True \ estimated | SAFE | CAUTION | OVERCROWDED |
|---|---|---|---|
| SAFE | **7 972** | 67 | 0 |
| CAUTION | 103 | **588** | 12 |
| OVERCROWDED | 0 | 12 | **3** |

- **No overcrowded zone is ever called SAFE,** and only 12 safe or caution zones are called overcrowded.
- **The test set has only 15 truly overcrowded zones.** Once occluded heads are excluded (they are not annotated,
  as in real datasets), few zones reach 4 people/m², so these 15 are thin evidence.
- **The video is the better test of the dangerous end.**

![gate queue](docs/gate_queue_frames.jpg)
![timeline](docs/gate_queue_timeline.png)

On the gate-queue video (exported MobileNetV3):
- **Counts:** off by 7.2 people per frame on average (the queue grows to about 200).
- **The densest zone is underestimated by 10–20 %** once it passes 3 people/m², so the estimate reaches
  OVERCROWDED at 83.0 s, against 73.5 s for the ground truth.
- **The rate alarm fires at 47.5 s, 26 s before the real crossing.** The same monitor on the ground-truth density
  fires at 44.5 s.
- **This is why the brief asks for the rate:** a level threshold alone would have warned 9.5 s late.

## Known limitations

- **Synthetic people are stylised** (shaded bodies, round heads). Train on ShanghaiTech / JHU-Crowd with the
  notebook before trusting it on real footage.
- **Dense zones are underestimated:** occlusion, and the 8 × 8 output cell, smooth the peaks. For safety, a
  narrower kernel, a wider decoder (section 3 and 5), or bias-correcting the top levels are the next steps.
- **The camera model assumes a flat plaza, no roll, and a known height and tilt.** Slopes, steps and the Jamarat
  bridge's levels need a per-zone ground model.
- **The alarm thresholds (0.6 people/m² per minute, 90 s) are illustrative.** They should be set with the site's
  crowd-safety team.

## Credits and references

- Y. Zhang et al., *Single-Image Crowd Counting via Multi-Column CNN* (MCNN, ShanghaiTech), CVPR 2016.
- Y. Li, X. Zhang, D. Chen, *CSRNet*, CVPR 2018.
- R. Guerrero-Gómez-Olmedo et al., *Extremely overlapping vehicle counting* (GAME metric), IbPRIA 2015.
- A. Chan, Z. Liang, N. Vasconcelos, *Privacy preserving crowd monitoring*, CVPR 2008 (perspective-normalised
  features).
- U. Weidmann, *Transporttechnik der Fussgänger*, 1993 (speed-density relation).
- G. K. Still, *Crowd dynamics* (PhD thesis, 2000) and gkstill.com (crowd densities and risk).

## Project layout

```
crowdsafe/          camera.py (projection, head-plane homography, pixel areas), synth.py (crowd scenes + the
                    gate-queue simulation), density.py (GT kernels, GAME), data.py, models.py (backbone + decoder,
                    scratch CNN), engine.py (feature cache, training, metrics), classical.py, safety.py (zones,
                    levels, overlay, rate monitor), experiments.py
make_dataset.py     render the dataset and the video
run_experiments.py  every experiment group (resumable), --export the final model
report.py           docs/RESULTS.md and the figures
estimate_density.py the tool: photos or video -> density, zones, levels, alarms
tools/              make_camera.py (camera.json from 3 measurements), train_shanghaitech.py (real data)
notebooks/          P17_crowd_colab.ipynb
samples/            best_model_local.pt, images/ (6 test images + cameras + true counts), video/ (gate queue)
runs/results.jsonl  all 73 runs     docs/ figures + RESULTS.md     tests/ 15 tests
```
