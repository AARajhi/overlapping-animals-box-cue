# E04os - plain RTMPose-s (no extra channel) + overlap oversampling: the same training file as R05os
# (ap10k-train-split1_os.json: 9,122 samples, animals with box IoU > 0.5 / 0.3 / 0.1 appear x6 / x3 / x2). One change against E04s. 3 seeds.
# Question: does showing the plain model more overlapping animals remove the wrong-animal errors?
_base_ = ["./plain_rtmpose-s.py"]
train_dataloader = dict(dataset=dict(ann_file="annotations/ap10k-train-split1_os.json"))
work_dir = "./work_dirs/E04os_rtmpose-s-oversample_ap10k_split1_seed0"
