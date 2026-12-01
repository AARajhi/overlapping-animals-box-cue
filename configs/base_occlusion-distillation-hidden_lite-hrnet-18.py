# E11b — E11 + double KD weight on keypoints hidden by the occluder (teacher peak under the object).
_base_ = ["./base_occlusion-distillation_lite-hrnet-18.py"]
model = dict(hidden_kd_extra=1.0)
work_dir = "./work_dirs/E11b_occkd-hid2_vitpose-b100e_to_litehrnet-18-300e_ap10k_split1_seed0"
