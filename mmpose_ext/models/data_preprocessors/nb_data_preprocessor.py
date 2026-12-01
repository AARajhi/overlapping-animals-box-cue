# Local addition. Not part of MMPose 1.3.2.
# Data preprocessor for 4-channel inputs (RGB + neighbour-box map, see datasets/transforms/neighbour_box_channel.py).
# MMEngine's ImgDataPreprocessor accepts only 1 or 3 mean values, so normalisation is switched off there and done here per channel.
# The transform already delivers RGB order, so no channel swap.
import torch

from mmpose.registry import MODELS

from .data_preprocessor import PoseDataPreprocessor


@MODELS.register_module()
class NBPoseDataPreprocessor(PoseDataPreprocessor):

    def __init__(self, mean4=(123.675, 116.28, 103.53, 127.5), std4=(58.395, 57.12, 57.375, 127.5), **kwargs):
        kwargs.pop("mean", None)
        kwargs.pop("std", None)
        kwargs.pop("bgr_to_rgb", None)
        super().__init__(mean=None, std=None, bgr_to_rgb=False, **kwargs)
        self.register_buffer("mean4", torch.tensor(mean4, dtype=torch.float32).view(1, -1, 1, 1), False)
        self.register_buffer("std4", torch.tensor(std4, dtype=torch.float32).view(1, -1, 1, 1), False)

    def forward(self, data, training=False):
        data = super().forward(data=data, training=training)
        x = data["inputs"]
        data["inputs"] = (x - self.mean4.to(x.device)) / self.std4.to(x.device)
        return data
