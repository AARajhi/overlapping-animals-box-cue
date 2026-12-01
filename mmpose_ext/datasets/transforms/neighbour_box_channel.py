# Local addition. Not part of MMPose 1.3.2.
# neighbour-aware input: instead of greying out the other animals in the image (NeighbourBoxDim),
# the model gets a 4th input channel = a map of the other animals' boxes (255 inside a neighbour's box, 0 elsewhere; never inside the
# target's own box; boxes with IoU >= 0.7 with the target are treated as the same animal). The RGB image is left unchanged.
# Must run after LoadImage / GetBBoxCenterScale and before RandomFlip / TopdownAffine (original image coordinates).
# This transform also converts BGR -> RGB itself, because MMPose's data preprocessor can only swap channels of 3-channel images:
# use it with data_preprocessor bgr_to_rgb=False, mean [123.675, 116.28, 103.53, 127.5], std [58.395, 57.12, 57.375, 127.5].
# Box source: ann_file (COCO: all other annotated boxes with the same image_id) or box_file (json {image_id: [[x, y, w, h], ...]}
# with the neighbour boxes in that image's coordinates, e.g. detected boxes for the APT-36K crops).
# Training robustness: each neighbour box is dropped with p_drop and shifted / resized by N(0, jitter) of its size.
# p_empty = probability that the whole map is left empty for a training sample (robustness to a detector that
# misses the neighbour / no boxes at all; default 0 = old behaviour).
# own=True = control: the map shows the target's own box (255 inside it) and no neighbours
# (is the gain neighbour information or only box geometry?). Default False = old behaviour.
# signed=True = four-level map: 0 background, 255 inside a neighbour's box only, 85 inside the target's box only,
# 170 contested (inside both). Background stays 0 so that the border filled by the affine warp reads as background.
# results['extra_nb_boxes'] (xyxy, set by PasteNeighbourAnimal) are added to the neighbour list. Defaults = old behaviour.
# skip_best=True = with detected boxes, leave out only the box that matches the target best (IoU >= 0.5)
# instead of every box with IoU >= iou_skip, so that real neighbours that overlap the target by more than 0.7 stay in the map
# (use with iou_skip > 1). random_box=True = control: the map shows a box of the target's size at a random place of the image
# (no target, no neighbours): does any box-shaped input help? fixed=True makes that place repeatable (val / test). Defaults = old behaviour.
# own=True, own_wrong=(lo, hi) = control: filled box at the target's centre with a random wrong size (see below).
import json
from collections import defaultdict

import cv2
import numpy as np
from mmcv.transforms import BaseTransform

from mmpose.registry import TRANSFORMS


@TRANSFORMS.register_module()
class NeighbourBoxChannel(BaseTransform):

    def __init__(
        self,
        ann_file=None,
        box_file=None,
        p_drop=0.0,
        jitter=0.0,
        iou_skip=0.7,
        p_empty=0.0,
        own=False,
        signed=False,
        skip_best=False,
        random_box=False,
        fixed=False,
        own_point=False,
        own_wrong=None,
    ):
        boxes = defaultdict(list)
        if ann_file:
            for a in json.load(open(ann_file))["annotations"]:
                x, y, w, h = a["bbox"]
                if w > 1 and h > 1:
                    boxes[a["image_id"]].append((a["id"], [x, y, x + w, y + h]))
        if box_file:
            for k, L in json.load(open(box_file)).items():
                for j, (x, y, w, h) in enumerate(L):
                    if w > 1 and h > 1:
                        boxes[int(k)].append((-1 - j, [x, y, x + w, y + h]))
        self.boxes = dict(boxes)
        self.p_drop, self.jitter, self.iou_skip, self.p_empty, self.own, self.signed = (
            p_drop,
            jitter,
            iou_skip,
            p_empty,
            own,
            signed,
        )
        self.skip_best, self.random_box, self.fixed = skip_best, random_box, fixed
        self.own_point = own_point
        self.own_wrong = own_wrong

    def transform(self, results):
        img = results["img"]
        H, W = img.shape[:2]
        m = np.zeros((H, W), np.uint8)
        tb = [float(v) for v in np.asarray(results["bbox"]).reshape(-1)[:4]]
        empty = self.p_empty > 0 and np.random.rand() < self.p_empty
        cand = list(self.boxes.get(results["img_id"], [])) + [
            (-1000 - j, list(b)) for j, b in enumerate(results.get("extra_nb_boxes", []))
        ]
        best = None
        if self.skip_best:
            bi = 0.5
            for i, ob in cand:
                if -1000 < i < 0:  # boxes read from box_file
                    ix = max(0.0, min(tb[2], ob[2]) - max(tb[0], ob[0]))
                    iy = max(0.0, min(tb[3], ob[3]) - max(tb[1], ob[1]))
                    inter = ix * iy
                    v = inter / (
                        (tb[2] - tb[0]) * (tb[3] - tb[1]) + (ob[2] - ob[0]) * (ob[3] - ob[1]) - inter + 1e-9
                    )
                    if v >= bi:
                        best, bi = i, v
        for i, ob in ([] if (empty or self.own or self.random_box) else cand):
            if self.skip_best and i == best:
                continue
            if i == results.get("id"):
                continue
            if self.p_drop > 0 and np.random.rand() < self.p_drop:
                continue
            ob = list(ob)
            if self.jitter > 0:
                w, h = ob[2] - ob[0], ob[3] - ob[1]
                cx, cy = (ob[0] + ob[2]) / 2 + np.random.randn() * self.jitter * w, (
                    ob[1] + ob[3]
                ) / 2 + np.random.randn() * self.jitter * h
                w, h = w * max(0.3, 1 + np.random.randn() * self.jitter), h * max(
                    0.3, 1 + np.random.randn() * self.jitter
                )
                ob = [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]
            ix = max(0.0, min(tb[2], ob[2]) - max(tb[0], ob[0]))
            iy = max(0.0, min(tb[3], ob[3]) - max(tb[1], ob[1]))
            inter = ix * iy
            union = (tb[2] - tb[0]) * (tb[3] - tb[1]) + (ob[2] - ob[0]) * (ob[3] - ob[1]) - inter + 1e-9
            if (not self.skip_best) and inter / union >= self.iou_skip:
                continue
            y0, y1, x0, x1 = (
                int(max(ob[1], 0)),
                int(max(min(ob[3], H), 0)),
                int(max(ob[0], 0)),
                int(max(min(ob[2], W), 0)),
            )
            if y1 > y0 and x1 > x0:
                m[y0:y1, x0:x1] = 255
        ty0, ty1, tx0, tx1 = (
            int(max(tb[1], 0)),
            int(max(min(tb[3], H), 0)),
            int(max(tb[0], 0)),
            int(max(min(tb[2], W), 0)),
        )
        if self.random_box:
            if not empty:
                rs = (
                    np.random.RandomState(int(results.get("id", 0)) % (2**31 - 1))
                    if self.fixed
                    else np.random
                )
                w, h = max(tb[2] - tb[0], 2.0), max(tb[3] - tb[1], 2.0)
                cx, cy = rs.uniform(0, W), rs.uniform(0, H)
                ry0, ry1, rx0, rx1 = (
                    int(max(cy - h / 2, 0)),
                    int(max(min(cy + h / 2, H), 0)),
                    int(max(cx - w / 2, 0)),
                    int(max(min(cx + w / 2, W), 0)),
                )
                m[ry0:ry1, rx0:rx1] = 255
        elif self.signed:
            m[ty0:ty1, tx0:tx1] = np.where(m[ty0:ty1, tx0:tx1] > 0, 170, 85).astype(np.uint8)
        elif self.own and (self.jitter > 0 or self.p_empty > 0):
            # robust own-box map for training - the drawn box is shifted / resized by N(0, jitter) of its size
            # (the crop itself is unchanged) and the map is left empty with p_empty, so the model does not trust the box blindly
            if not empty:
                w, h = tb[2] - tb[0], tb[3] - tb[1]
                cx, cy = (tb[0] + tb[2]) / 2 + np.random.randn() * self.jitter * w, (
                    tb[1] + tb[3]
                ) / 2 + np.random.randn() * self.jitter * h
                w, h = w * max(0.3, 1 + np.random.randn() * self.jitter), h * max(
                    0.3, 1 + np.random.randn() * self.jitter
                )
                jy0, jy1, jx0, jx1 = (
                    int(max(cy - h / 2, 0)),
                    int(max(min(cy + h / 2, H), 0)),
                    int(max(cx - w / 2, 0)),
                    int(max(min(cx + w / 2, W), 0)),
                )
                m[jy0:jy1, jx0:jx1] = 255
        elif self.own and self.own_wrong:
            # control - a filled box at the right centre with a wrong size: width and height are each
            # multiplied by an independent random factor, log-uniform in own_wrong = (lo, hi). Same kind and strength of signal as the
            # own-box map, right position, but no usable extent. fixed=True makes the factors repeatable per annotation (val / test).
            rs = np.random.RandomState(int(results.get("id", 0)) % (2**31 - 1)) if self.fixed else np.random
            fw, fh = np.exp(rs.uniform(np.log(self.own_wrong[0]), np.log(self.own_wrong[1]), 2))
            cx, cy, w, h = (
                (tb[0] + tb[2]) / 2,
                (tb[1] + tb[3]) / 2,
                (tb[2] - tb[0]) * fw,
                (tb[3] - tb[1]) * fh,
            )
            wy0, wy1, wx0, wx1 = (
                int(max(cy - h / 2, 0)),
                int(max(min(cy + h / 2, H), 0)),
                int(max(cx - w / 2, 0)),
                int(max(min(cx + w / 2, W), 0)),
            )
            m[wy0:wy1, wx0:wx1] = 255
        elif self.own and self.own_point:
            # control - the map marks only the centre of the target's box (a disc of radius 5% of the longer
            # box side), not its extent: is the gain "which animal" (position) or the box extent / scale?
            r = max(2, int(round(0.05 * max(tb[2] - tb[0], tb[3] - tb[1]))))
            cv2.circle(m, (int(round((tb[0] + tb[2]) / 2)), int(round((tb[1] + tb[3]) / 2))), r, 255, -1)
        else:
            m[ty0:ty1, tx0:tx1] = 255 if self.own else 0
        results["img"] = np.concatenate([img[:, :, ::-1], m[:, :, None]], axis=2)  # RGB + neighbour map
        return results
