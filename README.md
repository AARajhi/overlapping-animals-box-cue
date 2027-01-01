# Box cue for overlapping animals

Code and data lists for the paper "Keypoint Misassignment in Top-Down Pose Estimation of Overlapping Animals: Characterisation and Mitigation" by Abeer A. Rajhi (submitted to *Animals*, MDPI, December 2026).

## Contents
- `configs/` – MMPose 1.3.2 configs of the models in the paper (RTMPose-s/t/m, HRNet-W32, Lite-HRNet-18, MobileNetV2, ViTPose-B teacher, RTMO-s, pose-proposal baseline, two-fold APT-36K models T01/T02).
- `mmpose_ext/` – added MMPose modules: the neighbour-box channel transform, 4-channel backbones with a zero-initialised extra convolution, data preprocessor, distillers. Copy into the matching folders of MMPose 1.3.2; `heads_init.patch` is the one change to an existing MMPose file.
- `tools/` – test-set construction (overlap groups), two-fold split, end-to-end pipeline, statistics (seed-aware paired video bootstrap, Holm correction) and efficiency.
- `data_lists/` – APT-36K and APTv2 overlap test annotations (derived from the public datasets) and the APT-36K two-fold split.
- Release `v1.0` – `trained_weights.zip`, the trained weights of the main models (see "Trained weights").

## Model names
Names as in the paper and Supplementary Table S13. "Run ID" is the prefix of the training folders. Files starting with `base_` are shared settings that other configs build on.

| Name in the paper | Network | Config | Run ID |
|---|---|---|---|
| Plain model | rtmpose-s | `configs/plain_rtmpose-s.py` | E04s |
| Empty channel | rtmpose-s | `configs/empty-channel_rtmpose-s.py` | R04snb0 |
| Random region | rtmpose-s | `configs/random-region_rtmpose-s.py` | R08rand |
| Centre point | rtmpose-s | `configs/centre-point_rtmpose-s.py` | R09ctr |
| Wrong-size box | rtmpose-s | `configs/wrong-size-box_rtmpose-s.py` | R10ws |
| Own-box model | rtmpose-s | `configs/own-box_rtmpose-s.py` | R04sown |
| Own-box model, jitter | rtmpose-s | `configs/own-box-jitter_rtmpose-s.py` | R06ownJ |
| Four-level map | rtmpose-s | `configs/four-level-map_rtmpose-s.py` | R05sg |
| Neighbour-box model | rtmpose-s | `configs/neighbour-box_rtmpose-s.py` | R04snbE |
| Neighbour boxes, no empty-channel training | rtmpose-s | `configs/neighbour-box-no-empty-training_rtmpose-s.py` | R04snb |
| Neighbour boxes, no 0.7 rule | rtmpose-s | `configs/neighbour-box-no-0.7-rule_rtmpose-s.py` | R07nbK |
| Pose proposal (BUCTD-style), simulated errors | rtmpose-s | `configs/pose-proposal_rtmpose-s.py` | B01 |
| Pose proposal (BUCTD-style), RTMO-s errors | rtmpose-s | `configs/pose-proposal-rtmo-errors_rtmpose-s.py` | B02 |
| Oversampling | rtmpose-s | `configs/oversampling_rtmpose-s.py` | E04os |
| Synthetic overlap | rtmpose-s | `configs/synthetic-overlap_rtmpose-s.py` | E04sy |
| Neighbour-box model + oversampling | rtmpose-s | `configs/neighbour-box-oversampling_rtmpose-s.py` | R05os |
| Neighbour-box model + synthetic neighbours | rtmpose-s | `configs/neighbour-box-synthetic-overlap_rtmpose-s.py` | R05sy |
| Neighbour-box model, channel at every stage | rtmpose-s | `configs/neighbour-box-every-stage_rtmpose-s.py` | R05ms |
| Plain model, no random shift and scale | rtmpose-s | `configs/plain-no-shift-scale_rtmpose-s.py` | E05ns |
| Distillation from ViTPose-B | rtmpose-s | `configs/distillation_rtmpose-s.py` | R11s |
| Neighbour-box model + distillation | rtmpose-s | `configs/neighbour-box-distillation_rtmpose-s.py` | R11snbE |
| Overlap-rich training, plain (fold A) | rtmpose-s | `configs/overlap-rich-plain-foldA_rtmpose-s.py` | T01a |
| Overlap-rich training, plain (fold B) | rtmpose-s | `configs/overlap-rich-plain-foldB_rtmpose-s.py` | T01b |
| Overlap-rich training, neighbour-box (fold A) | rtmpose-s | `configs/overlap-rich-neighbour-box-foldA_rtmpose-s.py` | T02a |
| Overlap-rich training, neighbour-box (fold B) | rtmpose-s | `configs/overlap-rich-neighbour-box-foldB_rtmpose-s.py` | T02b |
| Plain model | rtmpose-t | `configs/plain_rtmpose-t.py` | E04t |
| Neighbour-box model | rtmpose-t | `configs/neighbour-box_rtmpose-t.py` | R04tnb |
| Plain model | rtmpose-m | `configs/plain_rtmpose-m.py` | E04m |
| Neighbour-box model | rtmpose-m | `configs/neighbour-box_rtmpose-m.py` | R04mnbE |
| Plain model | hrnet-w32 | `configs/plain_hrnet-w32.py` | E09 |
| Neighbour-box model | hrnet-w32 | `configs/neighbour-box_hrnet-w32.py` | H01 |
| Plain model | lite-hrnet-18 | `configs/plain_lite-hrnet-18.py` | E08 |
| Plain model | mobilenetv2 | `configs/plain_mobilenetv2.py` | M11b |
| Neighbour-box model | mobilenetv2 | `configs/neighbour-box_mobilenetv2.py` | N11b |
| ViTPose-B teacher | vitpose-b | `configs/teacher_vitpose-b.py` | E06 |
| One-stage model | rtmo-s | `configs/one-stage_rtmo-s.py` | O01A |

## Setup
Tested on Windows 11 with Python 3.10, PyTorch 2.11.0 (CUDA 12.8), MMPose 1.3.2, MMEngine 0.10.7, MMDetection 3.3.0 and mmcv-lite 2.1.0, on one NVIDIA RTX 5070 Ti GPU.

1. Clone MMPose 1.3.2 inside this folder as `mmpose/`. Copy the files of `mmpose_ext/` into the matching MMPose folders and apply `heads_init.patch`.
2. Place the datasets under `mmpose/data/` (see "Datasets").
3. Create a folder `records/` next to `tools/` and copy `data_lists/apt36k_folds_1127.json` into it. The tools write their results there.
4. Run every command from `mmpose/`, for example `python ../tools/compute_statistics.py`.

Order of work: build the overlap test sets (`tools/apt36k_build_overlap_test.py`, `tools/aptv2_build_overlap_test.py`), train and test each config with `tools/train.py` and `tools/test.py` of MMPose, then run `tools/compute_statistics.py`, which writes the result tables.

Configs that start with `check_` are 2-epoch trial runs of the config they name. Use them to test a setup before a full training.

## Paths to set before training
Three configs load the trained ViTPose-B teacher from a local training folder:
`teacher_pretrained="work_dirs/E06_vitpose-base-100e_ap10k_split1_seed0/best_coco_AP_epoch_100.pth"`.
They are `base_distillation_lite-hrnet-18.py` (used by the two MobileNetV2 configs), `distillation_rtmpose-s.py` and `neighbour-box-distillation_rtmpose-s.py`.
Train the teacher first with `configs/teacher_vitpose-b.py` and set this path to its checkpoint.

## Datasets
Download the datasets from their authors and place them under `data/` of MMPose:

| Dataset | Use in this study | Source | Licence as stated by the authors |
|---|---|---|---|
| AP-10K | training and validation | https://github.com/AlexTheBad/AP-10K | MIT (paper); CC BY 4.0 (repository) |
| APT-36K | overlap test set, two-fold overlap-rich training | https://github.com/pandorgan/APT-36K | CC BY 4.0 (paper); MIT (repository) |
| APTv2 | second overlap test set (152 of its frames, from 13 clips, are also in the APT-36K set under other clip names; Supplementary Table S16) | https://github.com/ViTAE-Transformer/APTv2 (data link in its README) | Apache-2.0 (repository) |

The files in `data_lists/` list the test animals and folds used in the paper; they refer to the images of these datasets by their original ids and file names.

## Models and pretrained weights
Code base: MMPose 1.3.2 (https://github.com/open-mmlab/mmpose), cloned inside this folder as `mmpose/` (see "Setup").

Pretrained weights downloaded automatically by the configs (from OpenMMLab):

| Network | Starting weights | Config |
|---|---|---|
| RTMPose-s | CSPNeXt-s, UDP AIC+COCO: https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/cspnext-s_udp-aic-coco_210e-256x192-92f5a029_20230130.pth | `plain_rtmpose-s.py` and all RTMPose-s variants |
| RTMPose-t | CSPNeXt-tiny, UDP AIC+COCO: https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/cspnext-tiny_udp-aic-coco_210e-256x192-cbed682d_20230130.pth | `plain_rtmpose-t.py`, `neighbour-box_rtmpose-t.py` |
| RTMPose-m, HRNet-W32, Lite-HRNet-18 | as in the MMPose AP-10K base configs these files build on | `plain_rtmpose-m.py`, `plain_hrnet-w32.py`, `plain_lite-hrnet-18.py` |
| ViTPose-B (teacher) | MAE ViT-B: https://download.openmmlab.com/mmpose/v1/pretrained_models/mae_pretrain_vit_base_20230913.pth | `teacher_vitpose-b.py` |
| MobileNetV2 | ImageNet, `mmcls://mobilenet_v2` | `base_mobilenetv2.py` |
| RTMO-s | COCO: https://download.openmmlab.com/mmpose/v1/projects/rtmo/rtmo-s_8xb32-600e_coco-640x640-8db55a59_20231211.pth | `one-stage_rtmo-s.py` |

## Trained weights
The release `v1.0` holds `trained_weights.zip` (358 MB) with the weights of the main models, all trained on AP-10K split 1. Pose models hold the `state_dict` used at test time; pass a file to `tools/test.py` of MMPose with the matching config. `README_weights.md` and `weights_manifest.tsv` in the ZIP list the files with their SHA-256 sums.

| File | Name in the paper | Config | Seed or recipe |
|---|---|---|---|
| `plain_rtmpose-s_seed0.pth`, `_seed1`, `_seed2` | Plain model | `configs/plain_rtmpose-s.py` | 0, 1, 2 |
| `neighbour-box_rtmpose-s_seed0.pth`, `_seed1`, `_seed2` | Neighbour-box model | `configs/neighbour-box_rtmpose-s.py` | 0, 1, 2 |
| `own-box_rtmpose-s_seed0.pth`, `_seed1`, `_seed2` | Own-box model | `configs/own-box_rtmpose-s.py` | 0, 1, 2 |
| `one-stage_rtmo-s_100e.pth` | RTMO-s, 100 epochs | `configs/one-stage_rtmo-s.py` | 100 epochs |
| `one-stage_rtmo-s_200e.pth` | RTMO-s, 200 epochs; also the RTMO-s detector | `configs/one-stage_rtmo-s.py` with `max_epochs=200` | 200 epochs |
| `one-stage_rtmo-s_100e-lr2x.pth` | RTMO-s, doubled learning rate | `configs/one-stage_rtmo-s.py` with `lr=0.000375` | 100 epochs |
| `detector_yolo11s_pipeline.pt` | Pipeline detector (YOLO11s) | Ultralytics YOLO11s | – |
| `detector_yolo11s_full-extent.pt` | Detector of full-extent neighbour boxes (YOLO11s) | Ultralytics YOLO11s | – |

## Reproducing the statistics tables
The tables of the paper come from `tools/compute_statistics.py`. It needs no GPU.

Train and test the models as described above; the prediction files are then written to `mmpose/work_dirs/`. Then run `tools/compute_statistics.py` from `mmpose/` (for APTv2, set `DS=aptv2`). For APT-36K, set `RE` to the folder of the RTMO-s detections made by `tools/e2e_rtmo_ap.py`, since the default in the script is a folder on the author's computer.

## Citation
Rajhi, A. A. Keypoint Misassignment in Top-Down Pose Estimation of Overlapping Animals: Characterisation and Mitigation. Submitted to *Animals* (MDPI), 2026 (manuscript animals-4842789).

Questions: please open an issue in this repository.

## Licence
This repository is released under the GNU Affero General Public License v3.0 (see `LICENSE`). The end-to-end detector uses Ultralytics YOLO11, which is distributed under the same licence. The datasets keep the licences of their authors (see "Datasets").
