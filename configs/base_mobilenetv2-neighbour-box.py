# N08 - neighbour-aware student: MobileNetV2 (M08) + 4th input channel with the other animals' boxes (MobileNetV2NB,
# NeighbourBoxChannel). Used as the student of N11b (distiller). Identical to M08 otherwise.
# Training boxes: all other annotated animals of the image (36% of training animals have one), each dropped with p 0.25 and jittered by 10%
# (robustness to detector errors, decided before running). Val/test: the other annotated boxes (AP-10K); APT-36K crops: box_file.
_base_ = ["./base_mobilenetv2.py"]
custom_imports = dict(
    imports=[
        "mmpose.datasets.transforms.neighbour_box_channel",
        "mmpose.models.backbones.mobilenet_v2_nb",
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
    backbone=dict(type="MobileNetV2NB"),
)
train_pipeline = [
    dict(type="LoadImage"),
    dict(type="GetBBoxCenterScale"),
    dict(
        type="NeighbourBoxChannel",
        ann_file="data/ap10k/annotations/ap10k-train-split1.json",
        p_drop=0.25,
        jitter=0.1,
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
work_dir = "./work_dirs/N08_mobilenetv2nb-300e_ap10k_split1_seed0"
# 4-channel normalisation moved into NBPoseDataPreprocessor (MMEngine accepts only 1 or 3 mean values).
