# E04sy - plain RTMPose-s (no extra channel) + synthetic overlap: with p 0.3 an animal cut-out
# (AP-10K train bank) is pasted so that its box overlaps the target's box (IoU 0.15-0.7), same settings as R05sy. One change against E04s. 3 seeds.
_base_ = ["./plain_rtmpose-s.py"]
custom_imports = dict(
    imports=["mmpose.engine.hooks.pipeline_switch_hook", "mmpose.datasets.transforms.paste_neighbour_animal"],
    allow_failed_imports=False,
)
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
_paste = dict(
    type="PasteNeighbourAnimal",
    bank_dir="data/occluders_ap10k_animals",
    p=0.3,
    hfrac=(0.6, 1.4),
    iou_range=(0.15, 0.7),
    max_hidden=0.3,
)
train_pipeline = [
    dict(type="LoadImage"),
    dict(type="GetBBoxCenterScale"),
    _paste,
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
    _paste,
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
work_dir = "./work_dirs/E04sy_rtmpose-s-synthoverlap_ap10k_split1_seed0"
