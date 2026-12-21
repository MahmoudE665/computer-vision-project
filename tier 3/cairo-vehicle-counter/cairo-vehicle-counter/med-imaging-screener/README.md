# Medical Imaging Screening Classifier

> **Research and education only.** This is not a medical device and does not give a clinical diagnosis. Do not use it to make decisions about any person.

**What and why:** A binary normal/abnormal screening pipeline for tasks such as pneumonia on chest X-rays or diabetic retinopathy on fundus photos, using a DenseNet121 or ConvNeXt-Tiny backbone. Abnormal cases are usually the minority and the mild ones are easiest to miss, so plain accuracy can look good while a screener fails at its job. This project corrects for imbalance, picks its decision threshold for a recall target on validation data, reports recall for each severity grade, and draws occlusion maps to show what the model relied on.

## Results: synthetic smoke test only

> These numbers come from **computer-drawn images**, not medical scans. They show that the code works and say nothing about clinical performance.
>
> ImageNet weights could not be downloaded in the test environment, so DenseNet121 was **trained from random initialisation with all layers trainable**. Transfer learning with a frozen backbone has unit tests for freezing but **has not been measured**.

![Confusion matrix, ROC curve and recall by severity grade](results/eval_metrics.png)

Setup: 1,200 images, 25% abnormal, split 779 train / 181 validation / 240 test, 128 px, 8 epochs, weighted loss, seed 42.

| Test metric (60 abnormal, 180 normal) | Value |
|---|---|
| Recall (sensitivity) | 0.867 (95% CI 0.758 to 0.931) |
| Precision | 0.867 |
| Specificity | 0.956 |
| F1 | 0.867 |
| ROC-AUC | 0.958 |
| Average precision | 0.939 |

The threshold was set for 0.90 recall on validation data and reached **0.867 on test, below the target**.

| Severity grade | Recall | Detected | 95% CI |
|---|---|---|---|
| 1 (subtlest) | **0.67** | 16 / 24 | 0.47 to 0.82 |
| 2 | 1.00 | 18 / 18 | 0.82 to 1.00 |
| 3 | 1.00 | 11 / 11 | 0.74 to 1.00 |
| 4 | 1.00 | 7 / 7 | 0.65 to 1.00 |

All 8 missed cases were grade 1. The single recall figure hides this.

### Occlusion maps

![Occlusion sensitivity for the first test image of each grade, with true lesions outlined](results/occlusion_map.png)

The examples are the first test image of each grade, not chosen for appearance. Across the 52 detected abnormal images, the hottest pixel fell on a true lesion in **38 (73%)**; a random pixel would do so about 2% of the time.

**Where the maps fail:** 20 of the 52 maps were weak (largest logit drop under 1.0), including 10 of 11 at grade 3 and all 7 at grade 4. With several lesions, hiding one leaves enough evidence elsewhere, so the output barely changes. A faint map therefore does **not** mean nothing is there. The colour floor at 1.0 was added after viewing the first figure, where noise had been stretched into bright hotspots.

Raw values: [metrics.json](results/metrics.json) and [localisation.json](results/localisation.json).

## How to run

```bash
pip install -r requirements.txt
python tests/generate_mock_scans.py --out data/mock_scans
python train.py --manifest data/mock_scans/manifest.csv --image-size 128 --epochs 8
python evaluate.py --manifest data/mock_scans/manifest.csv --stratify-column severity
python -m tests.smoke_figure
```

On the 2-core test machine, training took under 10 minutes and the last command about 10 minutes. With internet access, training loads ImageNet weights and freezes the backbone, so results will differ; add `--no-pretrained` to repeat this setup. The pinned `torch` from PyPI includes GPU libraries on Linux; see [pytorch.org](https://pytorch.org/get-started/locally/) for the CPU-only build.

Score any image with a trained model:

```bash
python infer.py --image path/to/image.png --out results/my_image.png
```

## Real datasets

Neither dataset was downloaded or run for this repository. Both need a Kaggle account; read and follow each dataset's terms.

**APTOS 2019 Blindness Detection** (accept the [competition rules](https://www.kaggle.com/c/aptos2019-blindness-detection) first):

```bash
kaggle competitions download -c aptos2019-blindness-detection -p data/aptos
unzip -q data/aptos/*.zip -d data/aptos
python prepare_data.py aptos data/aptos
python train.py --manifest data/aptos/manifest.csv --epochs 15 --hflip
python evaluate.py --manifest data/aptos/manifest.csv --stratify-column severity --results-dir results/aptos
```

Grades 1 to 4 count as abnormal. Use `--min-grade 2` for referable disease. The labels carry no patient ID, so two eyes of one person may land in different splits.

**Chest X-Ray Pneumonia** ([Kermany data on Kaggle](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia)):

```bash
kaggle datasets download -d paultimothymooney/chest-xray-pneumonia -p data/cxr --unzip
python prepare_data.py cxr data/cxr/chest_xray
python train.py --manifest data/cxr/chest_xray/manifest.csv --epochs 10
python evaluate.py --manifest data/cxr/chest_xray/manifest.csv --stratify-column subtype --results-dir results/cxr
```

It has no severity grades, so recall is broken down by bacterial or viral subtype. The official test folder is kept; patient IDs are inferred from file names, which is approximate. These are paediatric films from one source and should not be assumed to apply to adults or other hospitals.

For your own data, supply a CSV with `image` and `label` (0 or 1), plus optional `patient_id`, `split` and any column to stratify by. Image paths are relative to the CSV. De-identify data before use; DICOM files are not read.

## Method notes

- **Imbalance:** `--imbalance weights` (default), `sampler` or `none`. Only one correction is applied at a time.
- **Backbone:** `--backbone densenet121` or `convnext_tiny`. It is frozen when ImageNet weights load. If they do not, all layers train, because a frozen random network has little useful signal. `--freeze` overrides this.
- **Leakage:** splits are made by patient where `patient_id` exists, and `evaluate.py` rejects a manifest that does not reproduce the training split.
- **Scores** are not calibrated probabilities, and precision will change with disease prevalence.

## Tests

```bash
pytest
```

## Layout

```
medscreen/dataset.py           manifest, patient-level splits, imbalance handling
medscreen/model.py             backbones and head
medscreen/metrics.py           metrics, threshold, strata, plots
medscreen/interpretability.py  occlusion maps
train.py  evaluate.py  infer.py  prepare_data.py
tests/                         pytest suite, mock scan generator, smoke figure
results/                       outputs of the synthetic run
```

## What I learned

A good overall recall hid that every miss was in the mildest grade, so stratified reporting changed what I would conclude about the model. Occlusion maps were informative for single subtle lesions but nearly blank when evidence was redundant, so an explanation method needs testing just as a classifier does.

## Built with

Python, PyTorch, torchvision (DenseNet121, ConvNeXt-Tiny), scikit-learn, NumPy, Pillow, Matplotlib and pytest.

## License

[MIT](LICENSE). The licence covers this code only, not any dataset.
