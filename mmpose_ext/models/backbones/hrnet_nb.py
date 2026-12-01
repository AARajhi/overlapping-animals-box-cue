# Local addition. Not part of MMPose 1.3.2.
# HRNet with a 4th input channel (neighbour-box map), same design as CSPNeXtNB / MobileNetV2NB: the RGB path is the unchanged HRNet
# (ImageNet weights load as usual); the box map enters through its own 3x3 stride-2 convolution, initialised to zero and added to the
# output of conv1 -> at the start the network is exactly HRNet. Tests whether the box cue also helps a larger model.
import torch.nn as nn

from mmpose.registry import MODELS

from .hrnet import HRNet


@MODELS.register_module()
class HRNetNB(HRNet):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.nb_conv = nn.Conv2d(1, self.conv1.out_channels, 3, 2, 1, bias=False)

    def init_weights(self):
        super().init_weights()
        nn.init.zeros_(self.nb_conv.weight)

    def forward(self, x):
        rgb, nb = x[:, :3], x[:, 3:4]
        x = self.conv1(rgb) + self.nb_conv(nb)
        x = self.norm1(x)
        x = self.relu(x)
        x = self.conv2(x)
        x = self.norm2(x)
        x = self.relu(x)
        x = self.layer1(x)

        x_list = []
        for i in range(self.stage2_cfg["num_branches"]):
            if self.transition1[i] is not None:
                x_list.append(self.transition1[i](x))
            else:
                x_list.append(x)
        y_list = self.stage2(x_list)

        x_list = []
        for i in range(self.stage3_cfg["num_branches"]):
            if self.transition2[i] is not None:
                x_list.append(self.transition2[i](y_list[-1]))
            else:
                x_list.append(y_list[i])
        y_list = self.stage3(x_list)

        x_list = []
        for i in range(self.stage4_cfg["num_branches"]):
            if self.transition3[i] is not None:
                x_list.append(self.transition3[i](y_list[-1]))
            else:
                x_list.append(y_list[i])
        y_list = self.stage4(x_list)

        return tuple(y_list)
