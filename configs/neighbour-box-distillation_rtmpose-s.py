# R11snbE - RTMPose-s + box channel (safe version, R04snbE) + our occlusion-aware distillation (E11b recipe) adapted to
# the SimCC head (SimCCOcclusionDistiller: ViTPose-B heatmap -> sharpened x / y projections).
# Does the distillation also help the best backbone, and does it add to the box channel? 2 x 2 on RTMPose-s:
# E04s (nothing) / R11s (KD) / R04snbE (channel) / R11snbE (both), 3 seeds.
_base_ = ["./neighbour-box_rtmpose-s.py"]
custom_imports = dict(
    imports=[
        "mmpose.engine.hooks.pipeline_switch_hook",
        "mmpose.datasets.transforms.neighbour_box_channel",
        "mmpose.datasets.transforms.nb_split_merge",
        "mmpose.models.backbones.cspnext_nb",
        "mmpose.models.data_preprocessors.nb_data_preprocessor",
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
    student_cfg="../configs/neighbour-box_rtmpose-s.py",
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
        type="NBPoseDataPreprocessor",
        mean4=[123.675, 116.28, 103.53, 127.5],
        std4=[58.395, 57.12, 57.375, 127.5],
    ),
)
work_dir = "./work_dirs/R11snbE_occkd-simcc_vitpose-b_to_rtmpose-s-nbE_ap10k_split1_seed0"
