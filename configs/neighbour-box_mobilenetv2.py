# N11b - neighbour-aware student trained with our occlusion-aware distillation: = M11b (MobileNetV2 + exact E11b recipe)
# + the 4th input channel with the other animals' boxes (see td-hm_mobilenetv2nb_...). Teacher still sees the clean RGB crop only.
# Fair comparisons: M11b (no box channel) and M11b + test-time box dimming (same boxes, no learning). Question: does learning the
# neighbour cue beat the test-time trick, and does it survive detected boxes?
_base_ = ["./plain_mobilenetv2.py"]
custom_imports = dict(
    imports=[
        "mmpose.models.distillers.heatmap_distiller",
        "mmpose.models.distillers.occlusion_distiller",
        "mmpose.models.distillers.nb_distiller",
        "mmpose.datasets.transforms.neighbour_box_channel",
        "mmpose.models.backbones.mobilenet_v2_nb",
        "mmpose.models.data_preprocessors.nb_data_preprocessor",
    ],
    allow_failed_imports=False,
)
codec = dict(type="MSRAHeatmap", input_size=(256, 256), heatmap_size=(64, 64), sigma=2)
model = dict(
    type="NBOcclusionDistiller",
    student_cfg="../configs/base_mobilenetv2-neighbour-box.py",
    data_preprocessor=dict(
        _delete_=True,
        type="NBPoseDataPreprocessor",
        mean4=[123.675, 116.28, 103.53, 127.5],
        std4=[58.395, 57.12, 57.375, 127.5],
    ),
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
work_dir = "./work_dirs/N11b_occkd-hid2_vitpose-b100e_to_mobilenetv2nb-300e_ap10k_split1_seed0"
# 4-channel normalisation moved into NBPoseDataPreprocessor (MMEngine accepts only 1 or 3 mean values).
