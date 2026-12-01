# R04snbE - RTMPose-s + box channel, made safe without boxes: identical to R04snb except that in
# training the whole box map is left empty for 30% of the samples (p_empty 0.3, on top of p_drop 0.25 per box).
# Decision rule (fixed before running, 3 seeds): keep if without boxes it is no worse than plain RTMPose-s (overlap > 0.3 PCK within
# 0.5) AND with D1 boxes it loses <= 0.5 PCK vs R04snb.
# R04snb - RTMPose-s + neighbour-box channel.
# = E04s (plain_rtmpose-s.py, same recipe, same pretrained CSPNeXt) with:
#   backbone CSPNeXtNB (zero-initialised 3x3 stride-2 conv for the box map, added after the first stem conv),
#   NeighbourBoxChannel before RandomFlip (other annotated boxes; training: each dropped with p 0.25, jitter 10% - as N08/N11b),
#   NBSplit / NBMerge around the colour + Albumentation augmentations (they need a 3-channel BGR image; the map is never blurred or dropped out),
#   NBPoseDataPreprocessor (4-channel normalisation). No distillation (our heatmap KD does not fit the SimCC head).
# Fair comparison: E04s (+ test-time box dimming) with the same 3 seeds.
_base_ = ["./plain_rtmpose-s.py"]
custom_imports = dict(
    imports=[
        "mmpose.engine.hooks.pipeline_switch_hook",
        "mmpose.datasets.transforms.neighbour_box_channel",
        "mmpose.datasets.transforms.nb_split_merge",
        "mmpose.models.backbones.cspnext_nb",
        "mmpose.models.data_preprocessors.nb_data_preprocessor",
    ],
    allow_failed_imports=False,
)
model = dict(
    data_preprocessor=dict(
        _delete_=True,
        type="NBPoseDataPreprocessor",
        mean4=[123.675, 116.28, 103.53, 127.5],
        std4=[58.395, 57.12, 57.375, 127.5],
    ),
    backbone=dict(type="CSPNeXtNB"),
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
_nbtr = dict(
    type="NeighbourBoxChannel",
    ann_file="data/ap10k/annotations/ap10k-train-split1.json",
    p_drop=0.25,
    jitter=0.1,
    p_empty=0.3,
)
train_pipeline = [
    dict(type="LoadImage"),
    dict(type="GetBBoxCenterScale"),
    _nbtr,
    dict(type="RandomFlip", direction="horizontal"),
    dict(type="RandomHalfBody"),
    dict(type="RandomBBoxTransform", scale_factor=[0.6, 1.4], rotate_factor=80),
    dict(type="TopdownAffine", input_size=(256, 256)),
    dict(type="NBSplit"),
    dict(type="YOLOXHSVRandomAug"),
    _albu1,
    dict(type="NBMerge"),
    dict(type="GenerateTarget", encoder=_codec),
    dict(type="PackPoseInputs"),
]
train_pipeline_stage2 = [
    dict(type="LoadImage"),
    dict(type="GetBBoxCenterScale"),
    _nbtr,
    dict(type="RandomFlip", direction="horizontal"),
    dict(type="RandomHalfBody"),
    dict(type="RandomBBoxTransform", shift_factor=0.0, scale_factor=[0.75, 1.25], rotate_factor=60),
    dict(type="TopdownAffine", input_size=(256, 256)),
    dict(type="NBSplit"),
    dict(type="YOLOXHSVRandomAug"),
    _albu2,
    dict(type="NBMerge"),
    dict(type="GenerateTarget", encoder=_codec),
    dict(type="PackPoseInputs"),
]
val_pipeline = [
    dict(type="LoadImage"),
    dict(type="GetBBoxCenterScale"),
    dict(type="NeighbourBoxChannel", ann_file="data/ap10k/annotations/ap10k-val-split1.json"),
    dict(type="TopdownAffine", input_size=(256, 256)),
    dict(type="PackPoseInputs"),
]
test_pipeline = [
    dict(type="LoadImage"),
    dict(type="GetBBoxCenterScale"),
    dict(type="NeighbourBoxChannel", ann_file="data/ap10k/annotations/ap10k-test-split1.json"),
    dict(type="TopdownAffine", input_size=(256, 256)),
    dict(type="PackPoseInputs"),
]
train_dataloader = dict(dataset=dict(pipeline=train_pipeline))
val_dataloader = dict(dataset=dict(pipeline=val_pipeline))
test_dataloader = dict(dataset=dict(pipeline=test_pipeline))
custom_hooks = [
    dict(type="EMAHook", ema_type="ExpMomentumEMA", momentum=0.0002, update_buffers=True, priority=49),
    dict(type="PipelineSwitchHook", switch_epoch=210 - 30, switch_pipeline=train_pipeline_stage2),
]
default_hooks = dict(checkpoint=dict(max_keep_ckpts=1))
work_dir = "./work_dirs/R04snbE_rtmpose-s-nb-pempty03_ap10k_split1_seed0"
