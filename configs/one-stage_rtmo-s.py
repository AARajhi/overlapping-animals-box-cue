# RTMO recipe check A - 200 epochs instead of 100 (switch 90, last 20 without mosaic); batch 12, lr 1.875e-4 as O01r.
_base_ = ["./base_rtmo-s.py"]
train_cfg = dict(max_epochs=200, val_interval=10, dynamic_intervals=[(180, 1)])
param_scheduler = [
    dict(type="QuadraticWarmupLR", by_epoch=True, begin=0, end=5, convert_to_iter_based=True),
    dict(
        type="CosineAnnealingLR",
        eta_min=9.375e-6,
        begin=5,
        T_max=85,
        end=90,
        by_epoch=True,
        convert_to_iter_based=True,
    ),
    dict(type="ConstantLR", by_epoch=True, factor=2.5, begin=90, end=91),
    dict(
        type="CosineAnnealingLR",
        eta_min=9.375e-6,
        begin=91,
        T_max=89,
        end=180,
        by_epoch=True,
        convert_to_iter_based=True,
    ),
    dict(type="ConstantLR", by_epoch=True, factor=1, begin=180, end=200),
]
custom_hooks = [
    dict(
        type="YOLOXPoseModeSwitchHook",
        num_last_epochs=20,
        new_train_pipeline={{_base_.train_pipeline_stage2}},
        priority=48,
    ),
    dict(
        type="RTMOModeSwitchHook",
        epoch_attributes={
            90: {"proxy_target_cc": True, "loss_mle.loss_weight": 5.0, "loss_oks.loss_weight": 10.0}
        },
        priority=48,
    ),
    dict(type="SyncNormHook", priority=48),
    dict(
        type="EMAHook",
        ema_type="ExpMomentumEMA",
        momentum=0.0002,
        update_buffers=True,
        strict_load=False,
        priority=49,
    ),
]
work_dir = "./work_dirs/O01A_rtmo-s_ap10k_split1_seed0"
