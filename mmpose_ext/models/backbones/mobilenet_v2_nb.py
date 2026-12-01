# Local addition. Not part of MMPose 1.3.2.
# MobileNetV2 with a 4th input channel (neighbour-box map, see datasets/transforms/neighbour_box_channel.py).
# The RGB path is the unchanged MobileNetV2 (so the ImageNet weights load as usual); the extra channel enters through its own
# 3x3 stride-2 convolution, initialised to zero and added to the output of conv1 -> at the start the network is exactly MobileNetV2.
import torch.nn as nn

from mmpose.registry import MODELS

from .mobilenet_v2 import MobileNetV2


@MODELS.register_module()
class MobileNetV2NB(MobileNetV2):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.nb_conv = nn.Conv2d(1, self.conv1.conv.out_channels, 3, 2, 1, bias=False)

    def init_weights(self):
        super().init_weights()
        nn.init.zeros_(self.nb_conv.weight)

    def forward(self, x):
        rgb, nb = x[:, :3], x[:, 3:4]
        x = self.conv1(rgb) + self.nb_conv(nb)
        outs = []
        for i, layer_name in enumerate(self.layers):
            x = getattr(self, layer_name)(x)
            if i in self.out_indices:
                outs.append(x)
        return tuple(outs)
