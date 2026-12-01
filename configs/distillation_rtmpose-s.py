# R11s - RTMPose-s (plain, E04s recipe) + OUR occlusion-aware distillation adapted to the SimCC head. See R11snbE.
_base_ = ["./plain_rtmpose-s.py"]
custom_imports = dict(
    imports=[
        "mmpose.engine.hooks.pipeline_switch_hook",
        "mmpose.models.distillers.heatmap_distiller",
        "mmpose.models.distillers.occlusion_distiller",
        "mmpose.models.distillers.simcc_distiller",
    ],
    allow_failed_imports=False,
)
model = dict(
    _delete_=True,
    type="SimCCOcclusionDistiller",
    teacher_cfg="../configs/teacher_vitpose-b.py",
    student_cfg="../configs/plain_rtmpose-s.py",
    teacher_pretrained="work_dirs/E06_vitpose-base-100e_ap10k_split1_seed0/best_coco_AP_epoch_100.pth",
    hm_kd_weight=1.0,
    kd_all_keypoints=True,
    teacher_fp16=True,
    kd_power=8.0,
    occluder_dir="data/occluders_voc",
    occ_prob=1.0,
    area_range=(0.04, 0.16),
    max_occluders=1500,
    hidden_kd_extra=1.0,
    data_preprocessor=dict(
        type="PoseDataPreprocessor",
        mean=[123.675, 116.28, 103.53],
        std=[58.395, 57.12, 57.375],
        bgr_to_rgb=True,
    ),
)
work_dir = "./work_dirs/R11s_occkd-simcc_vitpose-b_to_rtmpose-s_ap10k_split1_seed0"
