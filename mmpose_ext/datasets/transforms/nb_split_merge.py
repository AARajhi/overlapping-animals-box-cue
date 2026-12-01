# Local addition. Not part of MMPose 1.3.2.
# For pipelines with colour / Albumentation augmentations that need a 3-channel BGR image (RTMPose recipe):
#   NBSplit takes the 4th channel (neighbour-box map from NeighbourBoxChannel) out into results['nb_map'] and turns the image back to BGR;
#   NBMerge puts it back (BGR -> RGB + map), so the colour augmentations never see the map and the map is never blurred or dropped out.
# Use: ... NeighbourBoxChannel (before RandomFlip) ... TopdownAffine, NBSplit, YOLOXHSVRandomAug, Albumentation, NBMerge, GenerateTarget ...
import numpy as np
from mmcv.transforms import BaseTransform

from mmpose.registry import TRANSFORMS


@TRANSFORMS.register_module()
class NBSplit(BaseTransform):

    def transform(self, results):
        img = results["img"]
        results["nb_map"] = np.ascontiguousarray(img[:, :, 3])
        results["img"] = np.ascontiguousarray(img[:, :, 2::-1])  # RGB -> BGR, 3 channels
        return results


@TRANSFORMS.register_module()
class NBMerge(BaseTransform):

    def transform(self, results):
        img = results["img"]
        results["img"] = np.concatenate([img[:, :, ::-1], results.pop("nb_map")[:, :, None]], axis=2)
        return results
