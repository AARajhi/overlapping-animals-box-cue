# E03 — ViTPose-B teacher on AP-10K (split 1)
# Recipe = MMPose ViTPose-B (COCO) config: MAE ImageNet-1K init, AdamW lr 5e-4, wd 0.1,
# layer-wise lr decay 0.75, drop-path 0.3, grad-clip 1.0, 210 epochs, steps 170/200.
# Changes for AP-10K / distillation:
#   * input 256x256 (AP-10K standard) instead of 256x192
#   * MSRAHeatmap 64x64 sigma 2 (same targets as the students, so teacher & student
#     heatmaps align 1:1 for distillation) instead of UDPHeatmap
#   * same data pipeline / evaluation as E01, E02 (inherited)
#   * mixed precision (AMP, fp16) for speed on RTX 5070 Ti
# Init uses MAE self-supervised ImageNet weights only (no keypoint labels, no animal pose data).
_base_ = [
    "../../mmpose/configs/animal_2d_keypoint/topdown_heatmap/ap10k/"
    "td-hm_hrnet-w32_8xb64-210e_ap10k-256x256.py"
]

randomness = dict(seed=0)
# Fixed 256x256 input -> let cuDNN pick fastest kernels.
# Same maths, ~5-15% faster; only last-digit rounding differences (within seed noise).
env_cfg = dict(cudnn_benchmark=True)

custom_imports = dict(
    imports=["mmpose.engine.optim_wrappers.layer_decay_optim_wrapper"], allow_failed_imports=False
)

optim_wrapper = dict(
    _delete_=True,
    type="AmpOptimWrapper",
    optimizer=dict(type="AdamW", lr=5e-4, betas=(0.9, 0.999), weight_decay=0.1),
    paramwise_cfg=dict(
        num_layers=12,
        layer_decay_rate=0.75,
        custom_keys={
            "bias": dict(decay_multi=0.0),
            "pos_embed": dict(decay_mult=0.0),
            "relative_position_bias_table": dict(decay_mult=0.0),
            "norm": dict(decay_mult=0.0),
        },
    ),
    constructor="LayerDecayOptimWrapperConstructor",
    clip_grad=dict(max_norm=1.0, norm_type=2),
)

model = dict(
    backbone=dict(
        _delete_=True,
        type="mmpretrain.VisionTransformer",
        arch="base",
        img_size=(256, 256),
        patch_size=16,
        qkv_bias=True,
        drop_path_rate=0.3,
        with_cls_token=False,
        out_type="featmap",
        patch_cfg=dict(padding=2),
        init_cfg=dict(
            type="Pretrained",
            checkpoint="https://download.openmmlab.com/mmpose/"
            "v1/pretrained_models/mae_pretrain_vit_base_20230913.pth",
        ),
    ),
    head=dict(in_channels=768, deconv_out_channels=(256, 256), deconv_kernel_sizes=(4, 4)),
)

default_hooks = dict(checkpoint=dict(max_keep_ckpts=1))
train_dataloader = dict(batch_size=64, num_workers=4)
work_dir = "./work_dirs/E03_vitpose-base_ap10k_split1_seed0"
