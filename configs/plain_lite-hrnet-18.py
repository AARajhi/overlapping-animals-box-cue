# E08 — Lite-HRNet-18 student, longer schedule (tests O21: student under-trained at 210 ep).
# Identical to E02 except: 300 epochs, LR steps scaled 170/200 of 210 -> 243/286 of 300.
_base_ = ["./base_lite-hrnet-18-210e.py"]

train_cfg = dict(max_epochs=300, val_interval=10)
param_scheduler = [
    dict(type="LinearLR", begin=0, end=500, start_factor=0.001, by_epoch=False),
    dict(type="MultiStepLR", begin=0, end=300, milestones=[243, 286], gamma=0.1, by_epoch=True),
]
work_dir = "./work_dirs/E08_litehrnet-18-300e_ap10k_split1_seed0"
