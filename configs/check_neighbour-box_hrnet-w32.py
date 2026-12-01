# 2-epoch check of H01 (HRNet-W32 + neighbour-box channel).
_base_ = ["./neighbour-box_hrnet-w32.py"]
train_cfg = dict(max_epochs=2, val_interval=1)
param_scheduler = [dict(type="LinearLR", begin=0, end=200, start_factor=0.001, by_epoch=False)]
work_dir = "./work_dirs/check_neighbour-box_hrnet-w32"
