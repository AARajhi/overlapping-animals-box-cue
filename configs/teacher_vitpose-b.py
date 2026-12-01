# E06 — Short-schedule ViTPose-B teacher (tests O12/O17: E03 plateaued from ~epoch 80).
# Identical to E03 except: 100 epochs, LR steps scaled 170/200 of 210 -> 80/95 of 100,
# and checkpoints kept every 20 epochs (so earlier, less-memorised teachers can be tried for KD).
_base_ = ["./base_vitpose-b-210e.py"]

train_cfg = dict(max_epochs=100, val_interval=10)
param_scheduler = [
    dict(type="LinearLR", begin=0, end=500, start_factor=0.001, by_epoch=False),
    dict(type="MultiStepLR", begin=0, end=100, milestones=[80, 95], gamma=0.1, by_epoch=True),
]
default_hooks = dict(checkpoint=dict(interval=20, max_keep_ckpts=5))
work_dir = "./work_dirs/E06_vitpose-base-100e_ap10k_split1_seed0"
