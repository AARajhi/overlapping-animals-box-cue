# E02 — Lite-HRNet-18 student baseline on AP-10K (split 1)
# Same data pipeline, schedule, optimizer and evaluation as the HRNet-W32 baseline (E01);
# only the backbone/head change. Backbone settings = MMPose COCO Lite-HRNet-18 config
# (trained from scratch, as in MMPose; no ImageNet weights are released for Lite-HRNet).
_base_ = [
    "../../mmpose/configs/animal_2d_keypoint/topdown_heatmap/ap10k/"
    "td-hm_hrnet-w32_8xb64-210e_ap10k-256x256.py"
]

randomness = dict(seed=0)
# Fixed 256x256 input -> let cuDNN pick fastest kernels.
# Same maths, ~5-15% faster; only last-digit rounding differences (within seed noise).
env_cfg = dict(cudnn_benchmark=True)

model = dict(
    backbone=dict(
        _delete_=True,
        type="LiteHRNet",
        in_channels=3,
        extra=dict(
            stem=dict(stem_channels=32, out_channels=32, expand_ratio=1),
            num_stages=3,
            stages_spec=dict(
                num_modules=(2, 4, 2),
                num_branches=(2, 3, 4),
                num_blocks=(2, 2, 2),
                module_type=("LITE", "LITE", "LITE"),
                with_fuse=(True, True, True),
                reduce_ratios=(8, 8, 8),
                num_channels=((40, 80), (40, 80, 160), (40, 80, 160, 320)),
            ),
            with_head=True,
        ),
    ),
    head=dict(in_channels=40),
)

train_dataloader = dict(batch_size=64, num_workers=4)
work_dir = "./work_dirs/E02_litehrnet-18_ap10k_split1_seed0"
