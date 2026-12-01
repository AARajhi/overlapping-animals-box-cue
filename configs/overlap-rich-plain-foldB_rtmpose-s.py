# T01b - plain RTMPose-s trained on AP-10K train split 1 plus fold B of the APT-36K overlap set
# (overlap-rich training data; folds are disjoint by source video, see tools/apt36k_make_folds.py). Same recipe as E04s.
# Evaluate only on fold A of APT-36K (and on all of APTv2). Checkpoint choice stays on AP-10K validation.
_base_ = ["./plain_rtmpose-s.py"]
train_dataloader = dict(
    dataset=dict(
        data_root="data/",
        ann_file="ap10k/annotations/ap10k-train-split1_plus_apt36kB.json",
        data_prefix=dict(img=""),
    )
)
work_dir = "./work_dirs/T01b_rtmpose-s_ap10k-plus-apt36kB_seed0"
