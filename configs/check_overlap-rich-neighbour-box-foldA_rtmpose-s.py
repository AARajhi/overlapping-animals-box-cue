# 2-epoch check of overlap-rich-neighbour-box-foldA_rtmpose-s.py, including the stage-2 pipeline switch.
_base_ = ["./overlap-rich-neighbour-box-foldA_rtmpose-s.py"]
train_cfg = dict(max_epochs=2, val_interval=1)
custom_hooks = [
    dict(type="EMAHook", ema_type="ExpMomentumEMA", momentum=0.0002, update_buffers=True, priority=49),
    dict(type="PipelineSwitchHook", switch_epoch=1, switch_pipeline={{_base_.train_pipeline_stage2}}),
]
param_scheduler = [dict(type="LinearLR", start_factor=1.0e-5, by_epoch=False, begin=0, end=200)]
work_dir = "./work_dirs/check_overlap-rich-neighbour-box-foldA_rtmpose-s"
