# E11 — occlusion-aware distillation (main method): teacher E06 sees the clean crop, student
# Lite-HRNet-18 (300 ep) sees the crop with one real VOC object pasted (same bank/size/prob as E13).
# KD on all 17 keypoints, weight 1.0; no extra weight on hidden keypoints here (hidden_kd_extra=0).
# Fair comparisons: E13 (same occlusion, no teacher) · E12 (same teacher, no occlusion) · E08 (neither).
_base_ = ["./base_distillation_lite-hrnet-18.py"]
custom_imports = dict(
    imports=["mmpose.models.distillers.heatmap_distiller", "mmpose.models.distillers.occlusion_distiller"],
    allow_failed_imports=False,
)
model = dict(
    type="OcclusionAwareDistiller",
    occluder_dir="data/occluders_voc",
    occ_prob=1.0,
    area_range=(0.04, 0.16),
    max_occluders=1500,
    hidden_kd_extra=0.0,
)
work_dir = "./work_dirs/E11_occkd_vitpose-b100e_to_litehrnet-18-300e_ap10k_split1_seed0"
