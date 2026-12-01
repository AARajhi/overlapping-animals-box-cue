# M11b - our occlusion-aware distillation (exact E11b recipe: teacher E06 sees the clean crop, student sees the crop with a
# pasted VOC object, KD on all 17 keypoints, extra weight 1.0 on hidden keypoints) with the second student MobileNetV2 (M08).
# Fair comparison = M08 (same student, no teacher, no occlusion). Only the student changes against E11b.
_base_ = ["./base_occlusion-distillation-hidden_lite-hrnet-18.py"]
model = dict(student_cfg="../configs/base_mobilenetv2.py")
work_dir = "./work_dirs/M11b_occkd-hid2_vitpose-b100e_to_mobilenetv2-300e_ap10k_split1_seed0"
# keep only the 2 newest epoch checkpoints (+ best). Keeping all 30 filled the C: drive (each distiller checkpoint is 477 MB).
default_hooks = dict(checkpoint=dict(max_keep_ckpts=2))
