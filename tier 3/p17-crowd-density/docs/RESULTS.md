# P17 results (synthetic crowds)

All numbers: `python run_experiments.py --groups all` on the synthetic dataset (400 train / 80 val / 120 test images, 80 images of an unseen site). MAE and RMSE are in people per image (test images hold 309 annotated people on average); GAME(3) adds up the count errors of 64 cells, so it also punishes density in the wrong place. Zone levels are scored on every 3 m x 3 m zone that is at least half visible.

## 1. Learning rate x optimizer (frozen MobileNetV3, 25 epochs, 2 seeds)

| optimizer | LR 0.1 | LR 0.03 | LR 0.01 | LR 0.003 | LR 0.001 | LR 0.0003 | LR 0.0001 |
|---|---|---|---|---|---|---|---|
| sgd | 304.1 | 37.3 | 23.4 | 22.3 | 29.8 | 47.9 | 72.1 |
| adam | 169.8 | 22.8 | 20.6 | 19.1 | 21.9 | 40.6 | 62.6 |
| adamw | 127.6 | 21.1 | 20.6 | 19.3 | 22.2 | 40.5 | 62.6 |

Test MAE, mean of 2 seeds. ![lr sweep](lr_sweep.png)

![training curves](training_curves.png)

## 2. Models: classical baselines, four pretrained backbones (best LR of 3 on validation), and a CNN trained from scratch

| model | test MAE | test RMSE | GAME(3) | new-site MAE | zone level accuracy | overcrowded zones caught | overcrowded called SAFE |
|---|---|---|---|---|---|---|---|
| blobs | 99.4 | 273.1 | 135.9 | 171.5 | 93.8 % | 6.7 % | 5 |
| texture | 114.4 | 195.6 | 171.8 | 179.0 | 93.9 % | 6.7 % | 5 |
| texture_perspective | 83.2 | 144.8 | 122.7 | 438.5 | 96.0 % | 0.0 % | 0 |
| mobilenetv3_large_100 (LR 0.003) | 18.6 | 46.4 | 49.1 | 56.5 | 97.8 % | 20.0 % | 0 |
| efficientnet_b0 (LR 0.003) | 14.2 | 28.4 | 45.6 | 35.3 | 97.7 % | 26.7 % | 0 |
| resnet18d (LR 0.003) | 22.1 | 47.3 | 56.7 | 68.5 | 97.2 % | 40.0 % | 0 |
| resnet50 (LR 0.003) | 16.9 | 49.7 | 45.7 | 31.6 | 97.8 % | 20.0 % | 0 |
| small CNN from scratch (LR 0.001) | 41.1 | 136.4 | 68.2 | 78.6 | 96.5 % | 0.0 % | 0 |

![models](models.png)

All backbone runs:

| run | test MAE | test RMSE | GAME(3) | new-site MAE | zone level accuracy | overcrowded zones caught | overcrowded called SAFE |
|---|---|---|---|---|---|---|---|
| mobilenetv3_large_100_lr0.001 | 20.1 | 58.7 | 52.6 | 47.3 | 97.4 % | 33.3 % | 0 |
| mobilenetv3_large_100_lr0.003 | 18.6 | 46.4 | 49.1 | 56.5 | 97.8 % | 20.0 % | 0 |
| efficientnet_b0_lr0.001 | 19.3 | 55.2 | 50.7 | 37.8 | 97.4 % | 13.3 % | 0 |
| efficientnet_b0_lr0.003 | 14.2 | 28.4 | 45.6 | 35.3 | 97.7 % | 26.7 % | 0 |
| resnet18d_lr0.001 | 23.4 | 71.9 | 58.8 | 51.8 | 97.1 % | 13.3 % | 0 |
| resnet18d_lr0.003 | 22.1 | 47.3 | 56.7 | 68.5 | 97.2 % | 40.0 % | 0 |
| resnet50_lr0.001 | 20.3 | 69.5 | 55.8 | 33.8 | 97.1 % | 26.7 % | 1 |
| resnet50_lr0.003 | 16.9 | 49.7 | 45.7 | 31.6 | 97.8 % | 20.0 % | 0 |
| scratch_lr0.001 | 41.1 | 136.4 | 68.2 | 78.6 | 96.5 % | 0.0 % | 0 |

## 3. Ground-truth density kernel (frozen MobileNetV3, Adam 1e-3)

| run | test MAE | test RMSE | GAME(3) | new-site MAE | zone level accuracy | overcrowded zones caught | overcrowded called SAFE |
|---|---|---|---|---|---|---|---|
| fixed_s2 | 20.9 | 56.6 | 50.2 | 70.8 | 97.2 % | 53.3 % | 0 |
| fixed_s4 | 21.3 | 61.2 | 49.4 | 56.8 | 97.4 % | 13.3 % | 0 |
| fixed_s8 | 22.1 | 62.8 | 52.4 | 59.9 | 97.3 % | 13.3 % | 0 |
| adaptive | 20.1 | 58.7 | 52.6 | 47.3 | 97.4 % | 33.3 % | 0 |
| perspective | 22.3 | 54.3 | 50.1 | 80.8 | 97.2 % | 60.0 % | 0 |

## 4. Density scale factor x optimizer

| run | test MAE | test RMSE | GAME(3) | new-site MAE | zone level accuracy | overcrowded zones caught | overcrowded called SAFE |
|---|---|---|---|---|---|---|---|
| sgd_scale1 | 87.2 | 220.9 | 132.3 | 140.5 | 94.8 % | 13.3 % | 5 |
| sgd_scale100 | 30.8 | 105.3 | 62.1 | 51.0 | 97.0 % | 26.7 % | 0 |
| sgd_scale1000 | 36.2 | 128.0 | 65.0 | 59.7 | 96.8 % | 20.0 % | 1 |
| adam_scale1 | 26.5 | 54.5 | 59.0 | 68.7 | 97.3 % | 40.0 % | 0 |
| adam_scale100 | 20.1 | 58.7 | 52.6 | 47.3 | 97.4 % | 33.3 % | 0 |
| adam_scale1000 | 32.1 | 116.1 | 62.8 | 35.0 | 96.8 % | 13.3 % | 1 |

## 5. Loss, LR schedule and decoder width

| run | test MAE | test RMSE | GAME(3) | new-site MAE | zone level accuracy | overcrowded zones caught | overcrowded called SAFE |
|---|---|---|---|---|---|---|---|
| loss_mse | 20.1 | 58.7 | 52.6 | 47.3 | 97.4 % | 33.3 % | 0 |
| loss_mse+count | 20.7 | 66.7 | 54.2 | 40.3 | 97.3 % | 33.3 % | 0 |
| loss_l1 | 24.0 | 69.4 | 51.9 | 29.2 | 97.3 % | 13.3 % | 0 |
| schedule_constant | 21.3 | 57.7 | 49.8 | 38.9 | 97.8 % | 13.3 % | 0 |
| schedule_warmup_cosine | 20.9 | 59.0 | 51.7 | 45.4 | 97.5 % | 26.7 % | 0 |
| decoder_width64 | 21.4 | 50.9 | 53.3 | 48.0 | 97.3 % | 73.3 % | 0 |

## 6. Frozen backbone vs fine-tuning its last third

| run | test MAE | test RMSE | GAME(3) | new-site MAE | zone level accuracy | overcrowded zones caught | overcrowded called SAFE |
|---|---|---|---|---|---|---|---|
| frozen_ref | 20.1 | 58.7 | 52.6 | 47.3 | 97.4 % | 33.3 % | 0 |
| partial_bbx0.1 | 43.7 | 170.6 | 71.2 | 35.8 | 96.4 % | 0.0 % | 4 |

![kernels](kernels.png)

![target scale](target_scale.png)

## 7. Safety levels of the best run on validation (backbones/resnet50_lr0.003)

Zones (3 m x 3 m) on the 120 test images, true level (rows) vs estimated level (columns):

| true \ estimated | SAFE | CAUTION | OVERCROWDED |
|---|---|---|---|
| SAFE | 7972 | 67 | 0 |
| CAUTION | 103 | 588 | 12 |
| OVERCROWDED | 0 | 12 | 3 |

![predicted vs true](pred_vs_true.png)

