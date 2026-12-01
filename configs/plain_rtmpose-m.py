# E04m - plain RTMPose-m (13.6 M parameters), same recipe as E04s; backbone CSPNeXt-m
# pretrained on human pose (AIC+COCO) as in the official config. Is the wrong-animal problem a matter of model size? 1 seed.
_base_ = ["../../../mmpose/configs/animal_2d_keypoint/rtmpose/ap10k/" "rtmpose-m_8xb64-210e_ap10k-256x256.py"]

randomness = dict(seed=0)
env_cfg = dict(cudnn_benchmark=True)
model = dict(backbone=dict(_scope_="mmpose"))
default_hooks = dict(checkpoint=dict(max_keep_ckpts=1))
work_dir = "./work_dirs/E04m_rtmpose-m_ap10k_split1_seed0"

# - run without mmdet.models (needs compiled mmcv ops; we have mmcv-lite) - -
# Same components, MMPose's own copies: CSPNeXt (mmpose.models.backbones), YOLOXHSVRandomAug
# (mmpose transforms), ExpMomentumEMA (mmpose.engine.hooks), PipelineSwitchHook (local copy of mmdet's).
custom_imports = dict(imports=["mmpose.engine.hooks.pipeline_switch_hook"], allow_failed_imports=False)
_codec = dict(
    type="SimCCLabel",
    input_size=(256, 256),
    sigma=(5.66, 5.66),
    simcc_split_ratio=2.0,
    normalize=False,
    use_dark=False,
)
_drop = dict(
    type="CoarseDropout",
    max_holes=1,
    max_height=0.4,
    max_width=0.4,
    min_holes=1,
    min_height=0.2,
    min_width=0.2,
)
_albu1 = dict(
    type="Albumentation",
    transforms=[dict(type="Blur", p=0.1), dict(type="MedianBlur", p=0.1), dict(_drop, p=1.0)],
)
_albu2 = dict(
    type="Albumentation",
    transforms=[dict(type="Blur", p=0.1), dict(type="MedianBlur", p=0.1), dict(_drop, p=0.5)],
)
train_pipeline = [
    dict(type="LoadImage"),
    dict(type="GetBBoxCenterScale"),
    dict(type="RandomFlip", direction="horizontal"),
    dict(type="RandomHalfBody"),
    dict(type="RandomBBoxTransform", scale_factor=[0.6, 1.4], rotate_factor=80),
    dict(type="TopdownAffine", input_size=(256, 256)),
    dict(type="YOLOXHSVRandomAug"),
    _albu1,
    dict(type="GenerateTarget", encoder=_codec),
    dict(type="PackPoseInputs"),
]
train_pipeline_stage2 = [
    dict(type="LoadImage"),
    dict(type="GetBBoxCenterScale"),
    dict(type="RandomFlip", direction="horizontal"),
    dict(type="RandomHalfBody"),
    dict(type="RandomBBoxTransform", shift_factor=0.0, scale_factor=[0.75, 1.25], rotate_factor=60),
    dict(type="TopdownAffine", input_size=(256, 256)),
    dict(type="YOLOXHSVRandomAug"),
    _albu2,
    dict(type="GenerateTarget", encoder=_codec),
    dict(type="PackPoseInputs"),
]
train_dataloader = dict(dataset=dict(pipeline=train_pipeline))
custom_hooks = [
    dict(type="EMAHook", ema_type="ExpMomentumEMA", momentum=0.0002, update_buffers=True, priority=49),
    dict(type="PipelineSwitchHook", switch_epoch=210 - 30, switch_pipeline=train_pipeline_stage2),
]

# - LR scaled to our batch (linear scaling rule) - -
# Official recipe: lr 4e-3 for total batch 512 (8 GPUs x 64). We train on 1 GPU x 64 -> lr x 64/512.
# The unscaled lr (4e-3) diverged at epoch 5-6 (loss 0.4 -> 47,329, AP 0.0 at epoch 10).
optim_wrapper = dict(optimizer=dict(lr=5e-4))
param_scheduler = [
    dict(type="LinearLR", start_factor=1.0e-5, by_epoch=False, begin=0, end=1000),
    dict(
        type="CosineAnnealingLR",
        eta_min=5e-4 * 0.05,
        begin=105,
        end=210,
        T_max=105,
        by_epoch=True,
        convert_to_iter_based=True,
    ),
]
