# H01 - HRNet-W32 + neighbour-box channel: does the cue also help a larger top-down model?
# = E09 (td-hm_hrnet-w32_1xb64-100e, same recipe and schedule) with the backbone HRNetNB (zero-initialised conv for the box map),
# NeighbourBoxChannel with the settings of R04snbE (box drop 0.25, jitter 10%, whole map empty for 30% of samples) and the 4-channel preprocessor.
# Fair comparison: E09 with the same seeds. 3 seeds.
_base_ = ["./plain_hrnet-w32.py"]
custom_imports = dict(
    imports=[
        "mmpose.datasets.transforms.neighbour_box_channel",
        "mmpose.models.backbones.hrnet_nb",
        "mmpose.models.data_preprocessors.nb_data_preprocessor",
    ],
    allow_failed_imports=False,
)
codec = dict(type="MSRAHeatmap", input_size=(256, 256), heatmap_size=(64, 64), sigma=2)
model = dict(
    data_preprocessor=dict(
        _delete_=True,
        type="NBPoseDataPreprocessor",
        mean4=[123.675, 116.28, 103.53, 127.5],
        std4=[58.395, 57.12, 57.375, 127.5],
    ),
    backbone=dict(type="HRNetNB"),
)
train_pipeline = [
    dict(type="LoadImage"),
    dict(type="GetBBoxCenterScale"),
    dict(
        type="NeighbourBoxChannel",
        ann_file="data/ap10k/annotations/ap10k-train-split1.json",
        p_drop=0.25,
        jitter=0.1,
        p_empty=0.3,
    ),
    dict(type="RandomFlip", direction="horizontal"),
    dict(type="RandomHalfBody"),
    dict(type="RandomBBoxTransform"),
    dict(type="TopdownAffine", input_size=(256, 256)),
    dict(type="GenerateTarget", encoder=codec),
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
work_dir = "./work_dirs/H01_hrnet-w32-nbE-100e_ap10k_split1_seed0"
