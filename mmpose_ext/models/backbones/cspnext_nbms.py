# Local addition. Not part of MMPose 1.3.2.
# CSPNeXtNB with multi-scale conditioning (external suggestion "design B": the map may fade after down-sampling): in addition to the
# input-level convolution of CSPNeXtNB, the neighbour map is average-pooled to the resolution of every backbone stage and added to
# that stage's output through its own 1x1 convolution, initialised to zero (so the start is exactly CSPNeXt / CSPNeXtNB).
import torch.nn as nn
import torch.nn.functional as F

from mmpose.registry import MODELS

from .cspnext_nb import CSPNeXtNB


@MODELS.register_module()
class CSPNeXtNBMS(CSPNeXtNB):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.nb_stage = nn.ModuleList()
        for name in self.layers[1:]:
            ch = getattr(self, name)[
                0
            ].conv.out_channels  # first conv of the stage = the stage's output width
            self.nb_stage.append(nn.Conv2d(1, ch, 1, bias=False))

    def init_weights(self):
        super().init_weights()
        for c in self.nb_stage:
            nn.init.zeros_(c.weight)

    def forward(self, x):
        rgb, nb = x[:, :3], x[:, 3:4]
        x = self.stem[0](rgb) + self.nb_conv(nb)
        x = self.stem[1:](x)
        outs = [x] if 0 in self.out_indices else []
        for i, layer_name in enumerate(self.layers[1:], start=1):
            x = getattr(self, layer_name)(x)
            x = x + self.nb_stage[i - 1](F.adaptive_avg_pool2d(nb, x.shape[-2:]))
            if i in self.out_indices:
                outs.append(x)
        return tuple(outs)
