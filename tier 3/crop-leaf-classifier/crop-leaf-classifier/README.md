---
title: Egyptian Crop Leaf-Disease Classifier
emoji: 🌿
colorFrom: green
colorTo: yellow
sdk: gradio
sdk_version: 6.34.0
python_version: "3.13"
app_file: app.py
license: mit
---

# Egyptian Crop Leaf-Disease Classifier

**What and why:** This project classifies leaf diseases in crops grown in Egypt (tomato, potato, maize, grape, pepper, strawberry) and asks how much a transfer-learned CNN actually gains over a classical computer vision baseline. It compares HSV colour histograms plus LBP/GLCM texture features with kNN against a frozen EfficientNet-B0 with a small trainable head, on an identical stratified test split, because a deep model is only worth its cost if it clearly beats the simple one. The training data it targets, PlantVillage, was not collected on Egyptian farms, so this is a research demo and not a diagnostic tool.

## Results: synthetic smoke test only

> These numbers come from **computer-drawn mock leaves**, not photographs. They show that the pipeline runs end to end. They say nothing about real disease recognition.
>
> The ImageNet weights could not be downloaded in the test environment, so the CNN used a **random, frozen backbone**. **Transfer learning has not been measured yet.**

![Accuracy and macro-F1 of both models on the synthetic smoke test](results/model_comparison.png)

| Model | Accuracy | Macro-F1 | Accuracy delta vs. kNN |
|---|---|---|---|
| kNN baseline (k=9) | 0.8333 | 0.8333 | baseline |
| EfficientNet-B0 (random init, 1 CPU epoch) | 0.8167 | 0.8154 | -1.7 pts |

Setup: 2 classes, 200 images each, split 280 train / 60 validation / 60 test, seed 42. The gap is a single test image, so treat the two models as tied. Confusion matrices are in [results/confusion_matrices.png](results/confusion_matrices.png) and raw values in [results/metrics.json](results/metrics.json).

**How the fallback was tuned:** the first CNN run scored 0.50 (chance). Two changes followed: features are now standardised using training-set statistics, and augmentation is turned off when the backbone is random. Both were made after seeing that first test score, so the CNN figure above is not a blind estimate.

## How to run

```bash
pip install -r requirements.txt
python tests/generate_mock_leaves.py --out data/mock_leaves
python -m src.baseline_knn --data-dir data/mock_leaves
python -m src.train_cnn --data-dir data/mock_leaves --epochs 1
python -m src.evaluate --data-dir data/mock_leaves
```

With internet access, `train_cnn` loads ImageNet weights and your CNN numbers will differ from the table. Add `--no-pretrained` to force the random backbone used here.

The pinned `torch` package from PyPI includes GPU libraries on Linux and is large. For a CPU-only machine, you can first install `torch` and `torchvision` from the CPU index described at [pytorch.org](https://pytorch.org/get-started/locally/).

## Run on PlantVillage

These commands have not been run as part of this repository's verification (only the folder names were checked). Use bash; in zsh, run `setopt shwordsplit` first.

```bash
git clone --depth 1 https://github.com/spMohanty/PlantVillage-Dataset data/plantvillage-repo
DATA=data/plantvillage-repo/raw/color
CROPS='Tomato Potato Corn_(maize) Grape Pepper,_bell Strawberry'
python -m src.baseline_knn --data-dir $DATA --crops $CROPS
python -m src.train_cnn --data-dir $DATA --crops $CROPS --epochs 10
python -m src.evaluate --data-dir $DATA --crops $CROPS --results-dir results/plantvillage
```

- Check the dataset's terms of use before redistributing images or a trained model.
- Confirm that the log says `backbone init=ImageNet`.
- PlantVillage contains several photos of some physical leaves. A random split can put them on both sides and inflate scores. The dataset repository includes `leaf-map.json`, which could be used for a grouped split; this code does not do that yet.
- Most images have plain backgrounds, so expect lower accuracy on field photos.
- PlantVillage has no wheat, rice or cotton classes.

## Demo

```bash
python app.py
```

The app reads `models/efficientnet_b0.pt` (override with `MODEL_PATH`). Weights are not committed to Git.

**Deploy to Hugging Face Spaces:** create a Gradio Space, upload this repository, then add your trained checkpoint at `models/efficientnet_b0.pt` (in the web file browser, or with `hf upload <user>/<space> models/efficientnet_b0.pt models/efficientnet_b0.pt --repo-type space`). Deployment has not been tested.

## Tests

```bash
pytest
```

## Layout

```
src/data.py          dataset scanning, stratified splits, seeds
src/baseline_knn.py  HSV + LBP + GLCM features, kNN
src/train_cnn.py     EfficientNet-B0 with a frozen backbone
src/evaluate.py      metrics, comparison table, plots
app.py               Gradio demo
tests/               pytest suite and mock leaf generator
results/             smoke-test outputs
```

Model selection (k for kNN, best epoch for the CNN) uses the validation split only. `evaluate` refuses to compare models trained on different splits. Seeds make repeat runs on the same machine and versions match; other hardware may differ slightly. Load only model files you trained yourself, since `knn.joblib` is a pickle.

## What I learned

A frozen backbone is only as useful as the features it produces: with random weights the head stayed at chance until those features were standardised and augmentation was removed. Even then it only matched hand-crafted colour and texture features on the mock data, so the case for a CNN has to be made with pretrained weights on real images.

## Built with

Python, PyTorch, torchvision, scikit-learn, scikit-image, NumPy, Pillow, Matplotlib, Gradio and pytest.

## License

[MIT](LICENSE)
