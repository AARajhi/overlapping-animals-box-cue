# M08 - second lightweight student: MobileNetV2 + SimpleBaseline head (about 9.6 M parameters), baseline without teacher.
# Answers "why Lite-HRNet?": is the occlusion-aware distillation gain specific to Lite-HRNet-18?
# Identical to E08 (same data pipeline, optimizer, 300 epochs, LR steps 243/286) except the backbone and head:
# backbone and head settings = MMPose's MobileNetV2 top-down config (ImageNet-pretrained backbone 'mmcls://mobilenet_v2', three deconv layers).
_base_ = ["./plain_lite-hrnet-18.py"]
codec = dict(type="MSRAHeatmap", input_size=(256, 256), heatmap_size=(64, 64), sigma=2)
model = dict(
    backbone=dict(
        _delete_=True,
        type="MobileNetV2",
        widen_factor=1.0,
        out_indices=(7,),
        init_cfg=dict(type="Pretrained", checkpoint="mmcls://mobilenet_v2"),
    ),
    head=dict(
        _delete_=True,
        type="HeatmapHead",
        in_channels=1280,
        out_channels=17,
        loss=dict(type="KeypointMSELoss", use_target_weight=True),
        decoder=codec,
    ),
)
work_dir = "./work_dirs/M08_mobilenetv2-300e_ap10k_split1_seed0"
# keep only the 2 newest epoch checkpoints (+ best). Keeping all 30 filled the C: drive (each distiller checkpoint is 477 MB).
default_hooks = dict(checkpoint=dict(max_keep_ckpts=2))
