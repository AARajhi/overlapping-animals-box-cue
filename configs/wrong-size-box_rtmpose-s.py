# R10ws - control: as R04sown (own-box channel) but the map is a filled box at the right centre with a
# wrong size (width and height each x a random factor, log-uniform 0.5-2; repeatable per animal at val / test). Same signal strength and
# position as the own-box map, no usable extent. If this model matches the plain model, the gain of the own-box map comes from its extent. 3 seeds.
# R04sown - control: RTMPose-s with a 4th channel that shows the target's own box
# (255 inside it) and NO neighbours. Same network, pipeline and recipe as R04snb. If the gain of the box channel were only
# "box geometry", this model would match R04snb on overlapping animals. Rule (fixed before running, 3 seeds): the gain is neighbour
# information if R04snb (D1 boxes) beats R04sown at overlap > 0.3 (PCK or swap, 95% CI excluding 0).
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
    own=True,
    own_wrong=(0.5, 2.0),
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
    dict(
        type="NeighbourBoxChannel",
        ann_file="data/ap10k/annotations/ap10k-val-split1.json",
        own=True,
        own_wrong=(0.5, 2.0),
        fixed=True,
    ),
    dict(type="TopdownAffine", input_size=(256, 256)),
    dict(type="PackPoseInputs"),
]
test_pipeline = [
    dict(type="LoadImage"),
    dict(type="GetBBoxCenterScale"),
    dict(
        type="NeighbourBoxChannel",
        ann_file="data/ap10k/annotations/ap10k-test-split1.json",
        own=True,
        own_wrong=(0.5, 2.0),
        fixed=True,
    ),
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
work_dir = "./work_dirs/R10ws_rtmpose-s-wrongsize_ap10k_split1_seed0"
