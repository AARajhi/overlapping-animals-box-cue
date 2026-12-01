# O01 - RTMO-s on AP-10K: one-stage crowd baseline. No boxes, no crops: the model
# finds all animals and their keypoints in the whole frame. = MMPose RTMO-s COCO recipe (rtmo-s_8xb32-600e_coco-640x640.py) with:
#   data: AP-10K split 1, class-agnostic copies of the annotation files (*_agn.json: every animal = category 1, because RTMO has one
#     class and turns category ids into class labels); 17 keypoints as COCO; AP-10K sigmas / flip pairs (configs/_base_/datasets/ap10k.py)
#   start: the COCO-trained RTMO-s (human pose), fine-tuned 200 epochs (600 on COCO); schedule scaled 600 -> 200 (switch 280 -> 90,
#     last 20 epochs without mosaic); lr 4e-3 x 32 / 256 = 5e-4 (1 GPU x 32, linear scaling as for RTMPose), eta_min scaled the same way
#   4 data workers (Windows paging file)
# Evaluation: class-agnostic keypoint AP on the APT-36K overlap frames (same measure as our end-to-end test) + swap rate.
# cut 200 -> 100 epochs (all schedule points halved: switch 45, last 10 without mosaic); file name kept for the queue.
# batch 16 -> 12 after a blue screen in dxgmms2.sys with the GPU at 15.8 of 16 GB; lr 2.5e-4 -> 1.875e-4 and eta_min 1.25e-5 -> 9.375e-6 (linear scaling).
_base_ = ["../../../mmpose/configs/body_2d_keypoint/rtmo/coco/rtmo-s_8xb32-600e_coco-640x640.py"]
randomness = dict(seed=0)
env_cfg = dict(cudnn_benchmark=True)
load_from = "https://download.openmmlab.com/mmpose/v1/projects/rtmo/rtmo-s_8xb32-600e_coco-640x640-8db55a59_20231211.pth"
train_cfg = dict(max_epochs=100, val_interval=10, dynamic_intervals=[(90, 1)])
default_hooks = dict(
    checkpoint=dict(type="CheckpointHook", interval=10, max_keep_ckpts=1, save_best="coco/AP", rule="greater")
)
optim_wrapper = dict(
    optimizer=dict(lr=1.875e-4)
)  # 20 Nov 19:40: batch 16 (batch 32 at up to 800 px = CUDA out of memory on 16 GB) -> lr 4e-3 x 16 / 256
param_scheduler = [
    dict(type="QuadraticWarmupLR", by_epoch=True, begin=0, end=5, convert_to_iter_based=True),
    dict(
        type="CosineAnnealingLR",
        eta_min=9.375e-6,
        begin=5,
        T_max=40,
        end=45,
        by_epoch=True,
        convert_to_iter_based=True,
    ),
    dict(type="ConstantLR", by_epoch=True, factor=2.5, begin=45, end=46),
    dict(
        type="CosineAnnealingLR",
        eta_min=9.375e-6,
        begin=46,
        T_max=44,
        end=90,
        by_epoch=True,
        convert_to_iter_based=True,
    ),
    dict(type="ConstantLR", by_epoch=True, factor=1, begin=90, end=100),
]
metafile = "configs/_base_/datasets/ap10k.py"
model = dict(
    backbone=dict(init_cfg=None),
    head=dict(assigner=dict(oks_calculator=dict(metainfo=metafile)), loss_oks=dict(metainfo=metafile)),
)
data_root = "data/ap10k/"
train_dataloader = dict(
    batch_size=12,
    num_workers=4,
    dataset=dict(
        type="AP10KDataset",
        data_root=data_root,
        ann_file="annotations/ap10k-train-split1_agn.json",
        data_prefix=dict(img="data/"),
    ),
)
val_dataloader = dict(
    num_workers=2,
    dataset=dict(
        type="AP10KDataset",
        data_root=data_root,
        ann_file="annotations/ap10k-val-split1_agn.json",
        data_prefix=dict(img="data/"),
    ),
)
test_dataloader = dict(
    num_workers=2,
    dataset=dict(
        type="AP10KDataset",
        data_root=data_root,
        ann_file="annotations/ap10k-test-split1_agn.json",
        data_prefix=dict(img="data/"),
    ),
)
val_evaluator = dict(ann_file=data_root + "annotations/ap10k-val-split1_agn.json")
test_evaluator = dict(ann_file=data_root + "annotations/ap10k-test-split1_agn.json")
custom_hooks = [
    dict(
        type="YOLOXPoseModeSwitchHook",
        num_last_epochs=10,
        new_train_pipeline={{_base_.train_pipeline_stage2}},
        priority=48,
    ),
    dict(
        type="RTMOModeSwitchHook",
        epoch_attributes={
            45: {"proxy_target_cc": True, "loss_mle.loss_weight": 5.0, "loss_oks.loss_weight": 10.0}
        },
        priority=48,
    ),
    dict(type="SyncNormHook", priority=48),
    dict(
        type="EMAHook",
        ema_type="ExpMomentumEMA",
        momentum=0.0002,
        update_buffers=True,
        strict_load=False,
        priority=49,
    ),
]
work_dir = "./work_dirs/O01_rtmo-s_ap10k_split1_seed0"
