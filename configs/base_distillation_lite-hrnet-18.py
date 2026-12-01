# E12 — Heatmap KD with the tuned recipe: teacher E06 (ViTPose-B, 100 ep, test 76.5)
#        > student Lite-HRNet-18, 300 ep. Fair comparison = E08 (same student, no KD, test 60.7).
# Everything else as E05 (KD weight 1.0, all 17 keypoints, frozen fp16 teacher).
_base_ = ["./plain_lite-hrnet-18.py"]
custom_imports = dict(imports=["mmpose.models.distillers.heatmap_distiller"], allow_failed_imports=False)
model = dict(
    _delete_=True,
    type="HeatmapDistiller",
    teacher_cfg="../configs/teacher_vitpose-b.py",
    student_cfg="../configs/plain_lite-hrnet-18.py",
    teacher_pretrained="work_dirs/E06_vitpose-base-100e_ap10k_split1_seed0/best_coco_AP_epoch_100.pth",
    hm_kd_weight=1.0,
    kd_all_keypoints=True,
    fea_kd_weight=0.0,
    teacher_fp16=True,
    data_preprocessor=dict(
        type="PoseDataPreprocessor",
        mean=[123.675, 116.28, 103.53],
        std=[58.395, 57.12, 57.375],
        bgr_to_rgb=True,
    ),
)
work_dir = "./work_dirs/E12_kd-hm_vitpose-b100e_to_litehrnet-18-300e_ap10k_split1_seed0"
