# Local addition. Not part of MMPose 1.3.2.
# CSPNeXt (RTMPose backbone) with a 4th input channel (neighbour-box map, datasets/transforms/neighbour_box_channel.py), same design
# as MobileNetV2NB: the RGB path is the unchanged CSPNeXt (pretrained weights load as usual); the box map enters through its own
# 3x3 stride-2 convolution, initialised to zero and added to the output of the first stem convolution -> at the start the network
# is exactly CSPNeXt.
import torch.nn as nn

from mmpose.registry import MODELS

from .cspnext import CSPNeXt


@MODELS.register_module()
class CSPNeXtNB(CSPNeXt):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.nb_conv = nn.Conv2d(1, self.stem[0].conv.out_channels, 3, 2, 1, bias=False)

    def init_weights(self):
        super().init_weights()
        nn.init.zeros_(self.nb_conv.weight)

    def forward(self, x):
        rgb, nb = x[:, :3], x[:, 3:4]
        x = self.stem[0](rgb) + self.nb_conv(nb)
        x = self.stem[1:](x)
        outs = [x] if 0 in self.out_indices else []
        for i, layer_name in enumerate(self.layers[1:], start=1):
            x = getattr(self, layer_name)(x)
            if i in self.out_indices:
                outs.append(x)
        return tuple(outs)
