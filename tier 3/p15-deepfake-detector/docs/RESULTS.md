# P15 results (synthetic faces)

Test set: 24 unseen identities, each with 1 real and 4 manipulated videos of 10 frames (120 videos, 1 200 face crops). Per-method columns are video-level AUCs of that method's fakes against the real videos. The last column re-scores the same videos after heavy JPEG re-compression (quality 35, like FF++ c40).

## 1. Frozen backbone, linear head: learning rate x optimizer (2 seeds)

| optimizer | LR 0.1 | LR 0.03 | LR 0.01 | LR 0.003 | LR 0.001 | LR 0.0003 | LR 0.0001 |
|---|---|---|---|---|---|---|---|
| sgd | 0.992 | 0.990 | 0.987 | 0.980 | 0.961 | 0.925 | 0.864 |
| adam | 0.983 | 0.984 | 0.987 | 0.988 | 0.986 | 0.980 | 0.954 |
| adamw | 0.976 | 0.984 | 0.987 | 0.988 | 0.986 | 0.980 | 0.954 |

Test video AUC (mean of 2 seeds). ![frozen LR sweep](lr_sweep_frozen.png)

## 2. Fine-tuning the last third of MobileNetV3: learning rate (Adam, 6 epochs)

| run | frame AUC | video AUC | video accuracy | deepfakes | faceswap | face2face | neuraltextures | video AUC after JPEG q35 |
|---|---|---|---|---|---|---|---|---|
| partial_lr0.0001 | 0.826 | 0.850 | 0.617 | 1.000 | 0.993 | 0.672 | 0.736 | 0.763 |
| partial_lr0.0003 | 0.899 | 0.928 | 0.650 | 1.000 | 1.000 | 0.845 | 0.865 | 0.824 |
| partial_lr0.001 | 0.981 | 0.993 | 0.917 | 1.000 | 1.000 | 0.984 | 0.988 | 0.960 |
| partial_lr0.003 | 0.991 | 0.999 | 0.892 | 1.000 | 1.000 | 0.998 | 0.998 | 0.978 |

![fine-tune LR](finetune_lr.png)

## 3. How much of the backbone to train (best LR)

| run | frame AUC | video AUC | video accuracy | deepfakes | faceswap | face2face | neuraltextures | video AUC after JPEG q35 |
|---|---|---|---|---|---|---|---|---|
| frozen_lr0.003 | 0.888 | 0.928 | 0.600 | 1.000 | 1.000 | 0.842 | 0.872 | 0.832 |
| full_lr0.003 | 0.989 | 0.997 | 0.950 | 1.000 | 0.997 | 0.997 | 0.997 | 0.986 |

## 4. Backbones (partial fine-tuning, best LR)

| run | frame AUC | video AUC | video accuracy | deepfakes | faceswap | face2face | neuraltextures | video AUC after JPEG q35 |
|---|---|---|---|---|---|---|---|---|
| efficientnet_b0_lr0.003 | 0.993 | 0.998 | 0.958 | 1.000 | 1.000 | 0.997 | 0.997 | 0.989 |
| resnet18d_lr0.003 | 0.911 | 0.946 | 0.658 | 1.000 | 0.995 | 0.896 | 0.894 | 0.880 |

## 5. What the fakes in training are: real manipulations, self-blended images (SBI), or both

| run | frame AUC | video AUC | video accuracy | deepfakes | faceswap | face2face | neuraltextures | video AUC after JPEG q35 |
|---|---|---|---|---|---|---|---|---|
| fakes_sbi | 0.875 | 0.899 | 0.542 | 1.000 | 0.889 | 0.845 | 0.863 | 0.787 |
| fakes_all+sbi | 0.996 | 1.000 | 0.942 | 1.000 | 1.000 | 0.998 | 1.000 | 0.993 |

## 7. JPEG re-compression augmentation (off here; on in every other run)

| run | frame AUC | video AUC | video accuracy | deepfakes | faceswap | face2face | neuraltextures | video AUC after JPEG q35 |
|---|---|---|---|---|---|---|---|---|
| no_jpeg_augmentation | 0.982 | 0.990 | 0.925 | 1.000 | 1.000 | 0.983 | 0.979 | 0.936 |

## 6. Generalisation to a manipulation never seen in training

| held-out method | trained on the other three | trained on all four | trained on SBI only (no fakes) |
|---|---|---|---|
| deepfakes | 1.000 | 1.000 | 1.000 |
| faceswap | 0.969 | 1.000 | 0.889 |
| face2face | 0.988 | 0.998 | 0.845 |
| neuraltextures | 0.995 | 0.998 | 0.863 |

![leave one out](leave_one_out.png)

## 8. From frames to a video verdict, and where the model looks (exported model)

| frames per video | mean P(fake) | median | majority vote |
|---|---|---|---|
| 1 | 0.991 | 0.991 | 0.906 |
| 2 | 0.996 | 0.996 | 0.950 |
| 4 | 0.998 | 0.998 | 0.982 |
| 6 | 0.999 | 0.999 | 0.989 |
| 10 | 0.999 | 0.999 | 0.994 |

Video AUC; random frames, 20 draws. ![aggregation](aggregation.png)

| method | Grad-CAM peak inside the true mask | occlusion peak inside | chance (mask share of the crop) |
|---|---|---|---|
| deepfakes | 72 % | 80 % | 39 % |
| faceswap | 62 % | 32 % | 38 % |
| face2face | 70 % | 98 % | 8 % |
| neuraltextures | 57 % | 95 % | 9 % |

![explanations](explain_examples.jpg)

