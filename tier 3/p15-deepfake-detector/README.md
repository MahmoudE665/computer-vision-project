# Deepfake / Face-Swap Frame Detector

CSE381 Computer Vision, Project 15 (Tier 3).

The pipeline:
1. **Find the face** in every frame (YuNet face detector).
2. **Classify the crop** as real or manipulated with a transfer-learned CNN.
3. **Turn the frame scores into one verdict** for the video.
4. **Show where the evidence is** with Grad-CAM and occlusion maps (the brief's stretch goal), and check those
   maps against the true manipulation masks.

Around the pipeline are 57 measured training runs. They vary:
- the **learning rate and optimizer** (frozen and fine-tuned);
- **how much of the network trains**;
- **the model**;
- **what the training fakes are** (including self-blended images, which need no fakes at all);
- **which manipulation is left out of training**;
- **JPEG robustness**.

This is the "creativity" part of the brief.

![where the model looks](docs/explain_examples.jpg)

*Coursework. The bundled model is trained on synthetic faces and is not a forensic tool.*

## Why synthetic faces, and what that means for the numbers

The real benchmarks (FaceForensics++, Celeb-DF, the DFDC data) are released only after an access request or a
competition agreement, and they contain real people's faces. So this repo works in two layers.

- **Everything was built and measured on synthetic data generated here.**
  - 160 made-up people (a 3D-shaded parametric face: skin tone, face shape, eyes, hair, beard, glasses, cap or
    hijab, pore texture), each with one "real" talking-head clip.
  - Each clip is faked **four ways, modelled on FaceForensics++'s four methods**:

    | Fake type | What is done |
    |---|---|
    | **deepfakes** | identity swap through a ~64 px generator: blurry, no pore texture, imperfect colour match, soft blending mask that flickers between frames |
    | **faceswap** | sharper graphics-based swap; the mouth does not follow the speech, stronger colour mismatch, harder mask edge |
    | **face2face** | same person; only the mouth region is re-rendered with a different movement |
    | **neuraltextures** | same person; mouth re-rendered with the checkerboard pattern of transposed-convolution upsampling |

  - **No real person's face is used anywhere in the repo.**
- **The notebook runs the same code on real data** once you have access:
  - `notebooks/P15_deepfake_colab.ipynb` (Colab or Kaggle GPU, no Google Drive needed);
  - `tools/prepare_videos.py` turns FF++ / Celeb-DF / the DFDC sample / any two folders of clips into the same
    face-crop format.

**Read the synthetic numbers as comparisons between methods, not as how well this works on real deepfakes.** Real
fakes are much harder; published FF++ (c23) frame accuracies are in the 0.9s for in-dataset tests and drop sharply
across datasets.

## Headline (synthetic test set: 24 unseen people × 5 videos × 10 frames)

| Question | Answer (measured) |
|---|---|
| Best model | MobileNetV3, last third fine-tuned, Adam LR 3e-3: **frame AUC 0.991, video AUC 0.999**. After heavy JPEG re-compression (quality 35): video AUC 0.978. |
| Does the learning rate matter? | Yes. Fine-tuning at LR 1e-4 reaches only video AUC **0.850**; at 3e-3 it reaches **0.999** (same 6 epochs). For a linear head on frozen features, SGD needs LR 0.1 (0.992) and falls to 0.864 at 1e-4, while Adam stays within 0.95-0.99 from 0.1 down to 1e-4. |
| Frozen vs fine-tuned | A linear head on frozen ImageNet features already scores video AUC 0.992 on these clean fakes. Fine-tuning still adds **+4.5 points of frame AUC** (0.946 → 0.991) and **+12 points after JPEG re-compression** (0.862 → 0.978). |
| Which model | EfficientNet-B0 is the most robust (video AUC 0.998, **0.989** after re-compression); MobileNetV3 0.999 / 0.978; ResNet18-D 0.946 / 0.880 at the same LR and epochs. |
| Training with no fakes at all | Self-blended images (SBI) only: video AUC **0.899** on fakes the model never saw. Adding SBI to the real fakes gives the best robustness: **1.000 clean, 0.993 re-compressed**. |
| An unseen manipulation | Leave one method out of training: its video AUC stays **0.969 – 1.000** (faceswap is the hardest to generalise to). |
| JPEG augmentation | Without it, re-compressed video AUC drops from 0.978 to **0.936**. |
| Frames → video | Averaging P(fake) over 4 frames already gives AUC 0.998; majority voting needs 10 frames for 0.994 and is worse at every count. |
| The verdict threshold | 0.5 calls only 89.2 % of test videos right. The threshold chosen on the **validation** videos (0.31) gives **96.7 %**: every real video right, every identity swap caught, 11 of 12 face2face and neuraltextures videos caught. |
| Where it looks | For the mouth-only fakes the occlusion map's hottest point is inside the manipulated region **98 % (face2face) and 95 % (neuraltextures)** of the time, against a chance level of 8 %. |

The full tables are in `docs/RESULTS.md`, written by `report.py` from `runs/results.jsonl`.

## Quick start

```bash
pip install -r requirements.txt

# score the bundled demo clips (2 made-up people x real + 4 fakes) with the bundled model
python detect_video.py samples/videos --model samples/best_model_local.pt --cam -o out

# your own clip or photo (the face is found automatically)
python detect_video.py my_clip.mp4 --every 3 --cam -o out

python -m pytest -q tests            # 12 tests, random weights, under a minute
```

To run everything from scratch (about 1.5 hours on a laptop CPU, about 15 min on a Colab T4):

```bash
python make_dataset.py --out data/synth                     # 9 200 face crops, ~5 min
python run_experiments.py --data data/synth --groups all --export samples/best_model_local.pt
python analysis.py --data data/synth --model samples/best_model_local.pt --out docs
python report.py --runs runs --out docs
```

For real data, use the notebook. It needs a GPU and one of FF++ / Celeb-DF v2 / DFDC; each has its own access
terms.

## Pipeline

1. **Face detection (Week 4/5 → a learned detector).**
   - YuNet, a 230 KB CNN face detector from OpenCV's model zoo (MIT licence), is bundled in `fakeface/models/`.
   - It finds 86 % of the synthetic faces.
   - OpenCV's Viola-Jones Haar cascade is the fallback, but it found only 24 % of these stylised faces.
   - The largest face is cropped as a square 1.3× the face box, so the blending boundary and a little background
     are inside the crop, then resized to 160 px and fed to the network at 128 px.
2. **Classifier (Week 12).**
   - An ImageNet-pretrained timm backbone plus a new one-logit head, trained with binary cross-entropy.
   - Three regimes, compared in the experiments:
     - **frozen**: only the head learns;
     - **partial**: the last third of the backbone also learns, at 1/10 of the head's LR;
     - **full**: everything learns.
   - Each epoch draws 4 frames from every video. Real frames are repeated so that real and fake carry equal
     weight (there are 4 fakes per real clip).
   - Augmentation: flips, small crops, and JPEG re-compression of half the images (quality 30–95).
   - The epoch with the best **validation** video AUC is kept.
3. **Frame → video.**
   - P(fake) is averaged over the frames. Median and majority vote are compared in the analysis.
   - The decision threshold (0.31) is chosen on the validation videos, as the best balanced accuracy, and stored
     in the model file.
4. **Interpretability (Week 12, the stretch goal).**
   - Grad-CAM on the last feature map, and occlusion: a grey 16 px square slid over the face, recording the drop
     in P(fake).
   - Both are checked with the "pointing game" against the true blending masks the generator saved.

## Experiments (what was varied and why)

All on the same identity-disjoint split: 112 people train, 24 validation, 24 test. Every run is scored on the clean
test videos and on the same videos re-compressed at JPEG quality 35.

| Group | Runs | What changes | What it answers |
|---|---|---|---|
| `lr_sweep` | 42 | 7 LRs (0.1 → 1e-4) × SGD / Adam / AdamW × 2 seeds, linear head on cached frozen MobileNetV3 features | how LR-sensitive each optimizer is, and how far frozen features get |
| `finetune_lr` | 4 | LR 3e-3 / 1e-3 / 3e-4 / 1e-4, last third fine-tuned | the LR when the backbone also moves |
| `depth` | 2 | frozen vs full fine-tuning at the best LR (partial is in `finetune_lr`) | how much of the network to train |
| `backbones` | 2 | EfficientNet-B0, ResNet18-D (MobileNetV3 is in `finetune_lr`) | change of model |
| `training_fakes` | 2 | self-blended images only; real fakes + SBI | can you train a detector without any deepfakes? |
| `leave_one_out` | 4 | train on 3 methods, test on the 4th | generalisation to a manipulation never seen |
| `compression` | 1 | no JPEG augmentation | robustness to re-compressed video |

### 1. Learning rate × optimizer, frozen backbone (test video AUC, mean of 2 seeds)

| Optimizer | 0.1 | 0.03 | 0.01 | 3e-3 | 1e-3 | 3e-4 | 1e-4 |
|---|---|---|---|---|---|---|---|
| SGD (momentum 0.9) | **0.992** | 0.990 | 0.987 | 0.980 | 0.961 | 0.925 | 0.864 |
| Adam | 0.983 | 0.984 | 0.987 | **0.988** | 0.986 | 0.980 | 0.954 |
| AdamW (wd 0.01) | 0.976 | 0.984 | 0.987 | **0.988** | 0.986 | 0.980 | 0.954 |

![frozen LR sweep](docs/lr_sweep_frozen.png)

- **SGD wants a learning rate 30× larger than Adam's.** It also loses 13 points over the range, while Adam loses 3.
- **AdamW only differs from Adam at the highest LRs.** Weight decay of 0.01 hardly matters for a 1 281-weight head.

### 2. Fine-tuning learning rate (MobileNetV3, last third trained, Adam, 6 epochs)

| LR | Frame AUC | Video AUC | Video AUC after JPEG q35 | Face2face | Neuraltextures |
|---|---|---|---|---|---|
| 1e-4 | 0.826 | 0.850 | 0.763 | 0.672 | 0.736 |
| 3e-4 | 0.899 | 0.928 | 0.824 | 0.845 | 0.865 |
| 1e-3 | 0.981 | 0.993 | 0.960 | 0.984 | 0.988 |
| **3e-3** | **0.991** | **0.999** | **0.978** | **0.998** | **0.998** |

![fine-tune LR](docs/finetune_lr.png)

- **With few epochs, a small LR never reaches the subtle mouth-only fakes.**
- **The identity swaps are caught at every LR.** Deepfakes and faceswap stay at 0.99–1.00.

### 3–7. How much to train, which model, which fakes, JPEG

| Run | Frame AUC | Video AUC | Video AUC after JPEG q35 |
|---|---|---|---|
| frozen backbone (end to end, 6 epochs) | 0.888 | 0.928 | 0.832 |
| partial, MobileNetV3 (the reference) | 0.991 | 0.999 | 0.978 |
| full fine-tuning, MobileNetV3 | 0.989 | 0.997 | 0.986 |
| partial, **EfficientNet-B0** | **0.993** | 0.998 | **0.989** |
| partial, ResNet18-D | 0.911 | 0.946 | 0.880 |
| trained on **self-blended images only** | 0.875 | 0.899 | 0.787 |
| trained on real fakes **+ SBI** | **0.996** | **1.000** | **0.993** |
| no JPEG augmentation | 0.982 | 0.990 | 0.936 |

**Frozen backbones.**
- The end-to-end "frozen" run (6 epochs, augmented) scores lower than the cached-feature head of part 1
  (40 epochs, no augmentation): 0.928 vs 0.993.
- So the frozen backbone needs many more passes than fine-tuning, whose best epoch was the third.

**ResNet18-D** is under-trained at the MobileNet LR and 6 epochs. Its best validation epoch is the last one.

**SBI** is the "creative" result.
- A detector that never saw a single fake, only real frames blended with altered copies of themselves, scores
  0.899.
- Added to the real fakes, SBI makes the model the most robust to compression.

### 6. Generalisation to an unseen manipulation (video AUC on that method)

| Held-out method | Trained on the other three | Trained on all four | SBI only (no fakes) |
|---|---|---|---|
| deepfakes | 1.000 | 1.000 | 1.000 |
| faceswap | **0.969** | 1.000 | 0.889 |
| face2face | 0.988 | 0.998 | 0.845 |
| neuraltextures | 0.995 | 0.998 | 0.863 |

![leave one out](docs/leave_one_out.png)

- On these synthetic fakes every method shares the same kind of evidence: a blending boundary and a resolution or
  texture mismatch. So leaving one out costs at most 3 points.
- On real benchmarks the drop is much larger. That is the main open problem in deepfake detection, and the
  notebook's FF++ run measures it.

### 8. From frames to a verdict, and where the model looks

| Frames per video | Mean P(fake) | Median | Majority vote |
|---|---|---|---|
| 1 | 0.991 | 0.991 | 0.906 |
| 2 | 0.996 | 0.996 | 0.950 |
| 4 | 0.998 | 0.998 | 0.982 |
| 10 | **0.999** | 0.999 | 0.994 |

Video AUC with random frames, 20 draws. Voting throws away the confidence of each frame, so it needs more frames
for the same AUC.

![aggregation](docs/aggregation.png)

Pointing game: is the hottest point of the map inside the true manipulation mask? 40 test fakes per method.

| Method | Grad-CAM | Occlusion | Chance (mask's share of the crop) |
|---|---|---|---|
| deepfakes | 72 % | 80 % | 39 % |
| faceswap | 62 % | 32 % | 38 % |
| face2face | 70 % | **98 %** | 8 % |
| neuraltextures | 58 % | **95 %** | 8 % |

- **Occlusion finds the re-rendered mouth almost every time.**
- **For faceswap, occlusion points at the hairline,** where the source's hair shows through the top of the mask
  (the second row of the figure at the top). That is outside the mask, so it counts as a miss, but it is real
  evidence.
- **Grad-CAM is coarser** (a 4 × 4 feature map at 128 px input).

### The bundled model on the demo clips

`python detect_video.py samples/videos` (48 frames each; mean P(fake); FAKE at 0.31 or more, the threshold chosen
on the validation videos and stored in the model file):

| Clip | person 901 | person 902 |
|---|---|---|
| real | REAL (0.00) | REAL (0.03) |
| deepfakes | FAKE (1.00) | FAKE (1.00) |
| faceswap | FAKE (0.97) | FAKE (0.99) |
| face2face | FAKE (0.38) | FAKE (0.74) |
| neuraltextures | FAKE (0.45) | FAKE (0.64) |

All 10 clips are right.
- At the textbook threshold of 0.5, person 901's two mouth-only fakes would be called REAL. Only 18 and 19 of
  their 48 frames are above 0.5, because the manipulated region is small.
- The threshold is chosen on validation, never on test. The outputs (scored videos, per-frame CSVs, Grad-CAM
  pictures) are in `samples/out/`.

## Known limitations

- **Synthetic faces are easier than real ones.**
  - The fakes have clean, consistent artifacts.
  - Real generators, real compression chains and real faces vary far more.
  - A model trained here will not transfer to real deepfakes. Train on FF++ / Celeb-DF with the notebook.
- **One face per frame (the largest).** Multi-person videos need face tracking.
- **The video verdict ignores time.** It does not use temporal inconsistency such as mask flicker between frames,
  which the synthetic deepfakes do have. A temporal model (frame differences, or a small 3D/recurrent head) is
  the natural next step.
- **Detection misses.** YuNet misses about 14 % of the synthetic faces. Those frames are skipped (`detect_video`)
  or use the known box (training data only).

## Credits

- **YuNet face detector:** Shiqi Yu et al., OpenCV model zoo, MIT licence (`fakeface/models/LICENSE_yunet.txt`).
- **Haar cascade:** OpenCV (Intel licence, in the file header).
- **Methods:**
  - A. Rössler et al., *FaceForensics++*, ICCV 2019 (the four manipulation types);
  - K. Shiohara, T. Yamasaki, *Detecting Deepfakes with Self-Blended Images*, CVPR 2022;
  - R. Selvaraju et al., *Grad-CAM*, ICCV 2017;
  - J. Zhang et al., *Top-down neural attention by excitation backprop*, ECCV 2016 (the pointing game);
  - L. Li et al., *Face X-ray*, CVPR 2020 (blending-boundary evidence).

## Project layout

```
fakeface/            render.py (synthetic faces + talking-head motion), manipulate.py (4 fakes + SBI),
                     detect.py (YuNet / Haar), data.py, models.py, engine.py (training, video aggregation, metrics),
                     explain.py (Grad-CAM, occlusion, pointing game), experiments.py, models/ (face detectors)
make_dataset.py      render the dataset and the demo clips
run_experiments.py   every experiment group, resumable; --export copies the best model
analysis.py          frames->video aggregation, threshold on validation, Grad-CAM/occlusion + pointing game
report.py            docs/RESULTS.md and the figures
detect_video.py      the tool: video/photo -> per-frame scores, verdict, scored video, Grad-CAM
tools/prepare_videos.py   FF++ / Celeb-DF / DFDC / your folders -> the same face-crop format
notebooks/           P15_deepfake_colab.ipynb (GPU run on synthetic and real data, no Drive needed)
samples/             best_model_local.pt (MobileNetV3, half precision), videos/ (10 demo clips), out/ (their results)
runs/results.jsonl   all 57 runs   docs/  figures + RESULTS.md + analysis.json
```
