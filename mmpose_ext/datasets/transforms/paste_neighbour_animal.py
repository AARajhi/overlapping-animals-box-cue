# Local addition. Not part of MMPose 1.3.2.
# synthetic overlap FOR THE pose model: AP-10K training has only 147 animals with box IoU > 0.5 with another animal (605 above 0.3).
# With probability p, an animal cut-out (bank from AP-10K split-1 train images, data/occluders_ap10k_animals, made 4 Nov) is pasted
# next to / over the target so that its box overlaps the target's box (IoU in iou_range), standing on about the same ground line.
# The pasted animal's box is passed on in results['extra_nb_boxes'] (xyxy) and enters the neighbour map (NeighbourBoxChannel).
# Placements that hide more than max_hidden of the target's labelled keypoints are rejected. The target's labels are unchanged.
# Must run after LoadImage / GetBBoxCenterScale and before NeighbourBoxChannel (3-channel BGR image, original image coordinates).
import json
import os

import cv2
import numpy as np
from mmcv.transforms import BaseTransform

from mmpose.registry import TRANSFORMS


@TRANSFORMS.register_module()
class PasteNeighbourAnimal(BaseTransform):

    def __init__(
        self,
        bank_dir="data/occluders_ap10k_animals",
        p=0.3,
        hfrac=(0.6, 1.4),
        iou_range=(0.15, 0.7),
        max_hidden=0.3,
        tries=10,
    ):
        self.bank_dir = bank_dir
        self.names = sorted(json.load(open(os.path.join(bank_dir, "bank.json"))).keys())
        self.p, self.hfrac, self.iou_range, self.max_hidden, self.tries = (
            p,
            hfrac,
            iou_range,
            max_hidden,
            tries,
        )

    def _load(self, name):
        return cv2.imdecode(np.fromfile(os.path.join(self.bank_dir, name), np.uint8), cv2.IMREAD_UNCHANGED)

    def transform(self, results):
        if np.random.rand() >= self.p:
            return results
        img = results["img"]
        H, W = img.shape[:2]
        tb = [float(v) for v in np.asarray(results["bbox"]).reshape(-1)[:4]]
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        if tw < 8 or th < 8:
            return results
        kp = np.asarray(results.get("keypoints", np.zeros((1, 0, 2)))).reshape(-1, 2)
        kv = np.asarray(results.get("keypoints_visible", np.zeros((1, 0)))).reshape(-1)[: len(kp)] > 0
        for _ in range(self.tries):
            a = self._load(self.names[np.random.randint(len(self.names))])
            if a is None or a.ndim != 3 or a.shape[2] != 4:
                continue
            oh = int(round(np.random.uniform(*self.hfrac) * th))
            ow = int(round(a.shape[1] * oh / a.shape[0]))
            if oh < 8 or ow < 8 or oh > 3 * H or ow > 3 * W:
                continue
            x0 = int(round(np.random.uniform(tb[0] - ow, tb[2])))
            y0 = int(round(tb[3] + np.random.randn() * 0.1 * th - oh))
            ob = [x0, y0, x0 + ow, y0 + oh]
            ix = max(0.0, min(tb[2], ob[2]) - max(tb[0], ob[0]))
            iy = max(0.0, min(tb[3], ob[3]) - max(tb[1], ob[1]))
            inter = ix * iy
            iou = inter / (tw * th + ow * oh - inter + 1e-9)
            if not (self.iou_range[0] <= iou <= self.iou_range[1]):
                continue
            a = cv2.resize(a, (ow, oh), interpolation=cv2.INTER_AREA if oh < a.shape[0] else cv2.INTER_LINEAR)
            if np.random.rand() < 0.5:
                a = a[:, ::-1]
            alpha = a[:, :, 3].astype(np.float32) / 255.0
            if kv.any():
                px = np.round(kp[kv, 0]).astype(int) - x0
                py = np.round(kp[kv, 1]).astype(int) - y0
                ins = (px >= 0) & (px < ow) & (py >= 0) & (py < oh)
                hid = np.zeros(len(px), bool)
                hid[ins] = alpha[py[ins], px[ins]] > 0.5
                if hid.mean() > self.max_hidden:
                    continue
            X0, Y0, X1, Y1 = max(0, x0), max(0, y0), min(W, x0 + ow), min(H, y0 + oh)
            if X1 - X0 < 4 or Y1 - Y0 < 4:
                continue
            out = img.copy()
            al = alpha[Y0 - y0 : Y1 - y0, X0 - x0 : X1 - x0, None]
            out[Y0:Y1, X0:X1] = (
                al * a[Y0 - y0 : Y1 - y0, X0 - x0 : X1 - x0, :3].astype(np.float32)
                + (1 - al) * out[Y0:Y1, X0:X1].astype(np.float32)
            ).astype(np.uint8)
            results["img"] = out
            results["extra_nb_boxes"] = [[float(X0), float(Y0), float(X1), float(Y1)]]
            return results
        return results
