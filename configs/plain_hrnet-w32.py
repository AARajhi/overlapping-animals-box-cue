# E09 — HRNet-W32, shorter schedule (tests O21 for a mid-size model, 28.5 M params).
# Identical to E01 (official MMPose AP-10K config, batch 64 on 1 GPU) except:
# 100 epochs, LR steps 80/95, seed 0, cudnn_benchmark (E01 used defaults).
_base_ = [
    "../../mmpose/configs/animal_2d_keypoint/topdown_heatmap/ap10k/"
    "td-hm_hrnet-w32_8xb64-210e_ap10k-256x256.py"
]

randomness = dict(seed=0)
env_cfg = dict(cudnn_benchmark=True)
train_cfg = dict(max_epochs=100, val_interval=10)
param_scheduler = [
    dict(type="LinearLR", begin=0, end=500, start_factor=0.001, by_epoch=False),
    dict(type="MultiStepLR", begin=0, end=100, milestones=[80, 95], gamma=0.1, by_epoch=True),
]
default_hooks = dict(checkpoint=dict(max_keep_ckpts=1))
work_dir = "./work_dirs/E09_hrnet-w32-100e_ap10k_split1_seed0"
