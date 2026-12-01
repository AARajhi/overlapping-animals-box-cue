# Local addition. Not part of MMPose 1.3.2.
# buctd-style conditioning. BUCTD (Zhou et al., ICCV 2023) gives a top-down model the pose predicted by a
# bottom-up model as an extra input ("conditional top-down"). Their code needs PyTorch 1.8 and HRNet-W48 and cannot run here, so this is
# a lightweight re-implementation inside our framework: the 4th input channel (the one that holds the neighbour-box map in our model)
# holds a drawing of a pose proposal for the target: limbs as thin lines (value 40) and keypoints as filled discs whose value encodes the
# keypoint type (75 ... 255 in steps of 20; left and right keypoints of a pair share a value, so that a horizontal flip of the image stays
# consistent). 0 = background. Same backbone (CSPNeXtNB), same recipe as R04snbE.
# Proposal source:
#   ann_file -> generative sampling from the annotation, as BUCTD recommends for training: every labelled keypoint of the target is
#                dropped (p_miss), replaced by the same keypoint of the most-overlapping neighbour (p_swap), replaced by its own left/right
#                counterpart (p_inv), moved far (p_far, sd jit_far x box side) or moved a little (sd jit x box side); with p_empty the
#                whole map is empty (target not found by the bottom-up model). fixed=True makes the sample repeatable (val).
#   prop_file -> json {image_id: [[x, y, score] x 17]}: the pose predicted by the bottom-up model for the target of that image, in that
#                image's coordinates; keypoints with score < score_thr are not drawn. Images without an entry get an empty map.
#   neither -> empty map.
# Model B02: key='id' reads prop_file by annotation id (original images with several animals, i.e. training on the real
# predictions of the bottom-up model); p_drop_prop = probability that a proposal from prop_file is left out in training. Defaults = old behaviour.
# Must run after LoadImage / GetBBoxCenterScale and before RandomFlip / TopdownAffine (original image coordinates). Converts BGR -> RGB
# itself, like NeighbourBoxChannel (use NBPoseDataPreprocessor).
import json
from collections import defaultdict

import cv2
import numpy as np
from mmcv.transforms import BaseTransform

from mmpose.registry import TRANSFORMS

FLIP = [1, 0, 2, 3, 4, 8, 9, 10, 5, 6, 7, 14, 15, 16, 11, 12, 13]
GROUP = [
    0,
    0,
    1,
    2,
    3,
    4,
    5,
    6,
    4,
    5,
    6,
    7,
    8,
    9,
    7,
    8,
    9,
]  # eyes, nose, neck, tail, shoulder, elbow, front paw, hip, knee, back paw
LEVEL = [75 + 20 * g for g in GROUP]
SKEL = [
    [0, 1],
    [0, 2],
    [1, 2],
    [2, 3],
    [3, 4],
    [3, 5],
    [5, 6],
    [6, 7],
    [3, 8],
    [8, 9],
    [9, 10],
    [4, 11],
    [11, 12],
    [12, 13],
    [4, 14],
    [14, 15],
    [15, 16],
]


@TRANSFORMS.register_module()
class PoseProposalChannel(BaseTransform):

    def __init__(
        self,
        ann_file=None,
        prop_file=None,
        fixed=False,
        p_empty=0.15,
        p_miss=0.1,
        p_swap=0.1,
        p_inv=0.05,
        p_far=0.1,
        jit=0.03,
        jit_far=0.2,
        score_thr=0.3,
        key="img_id",
        p_drop_prop=0.0,
    ):
        self.anns, self.by_img, self.props = {}, defaultdict(list), None
        if ann_file:
            for a in json.load(open(ann_file))["annotations"]:
                self.anns[a["id"]] = (
                    np.array(a["keypoints"], float).reshape(-1, 3),
                    [float(v) for v in a["bbox"]],
                )
                self.by_img[a["image_id"]].append(a["id"])
        if prop_file:
            self.props = {
                int(k): np.array(v, float).reshape(-1, 3) for k, v in json.load(open(prop_file)).items()
            }
        self.fixed, self.p_empty, self.p_miss, self.p_swap, self.p_inv, self.p_far = (
            fixed,
            p_empty,
            p_miss,
            p_swap,
            p_inv,
            p_far,
        )
        self.jit, self.jit_far, self.score_thr = jit, jit_far, score_thr
        self.key, self.p_drop_prop = key, p_drop_prop

    def sample(self, results, L):
        """noisy pose proposal from the annotation of the target; returns [[x, y, 1 or 0] x 17]"""
        rs = np.random.RandomState(int(results.get("id", 0)) % (2**31 - 1)) if self.fixed else np.random
        P = np.zeros((17, 3))
        if results.get("id") not in self.anns or rs.rand() < self.p_empty:
            return P
        G, tb = self.anns[results["id"]]
        nb, bi = None, 0.0
        for j in self.by_img.get(results["img_id"], []):
            if j != results["id"]:
                ob = self.anns[j][1]
                ix = max(0.0, min(tb[0] + tb[2], ob[0] + ob[2]) - max(tb[0], ob[0]))
                iy = max(0.0, min(tb[1] + tb[3], ob[1] + ob[3]) - max(tb[1], ob[1]))
                inter = ix * iy
                v = inter / (tb[2] * tb[3] + ob[2] * ob[3] - inter + 1e-9)
                if v > bi:
                    nb, bi = self.anns[j][0], v
        for k in range(17):
            if G[k, 2] <= 0:
                continue
            u = rs.rand()
            src, sd = G[k, :2], self.jit
            if u < self.p_miss:
                continue
            elif u < self.p_miss + self.p_swap:
                if nb is not None and nb[k, 2] > 0:
                    src = nb[k, :2]
            elif u < self.p_miss + self.p_swap + self.p_inv:
                if FLIP[k] != k and G[FLIP[k], 2] > 0:
                    src = G[FLIP[k], :2]
            elif u < self.p_miss + self.p_swap + self.p_inv + self.p_far:
                sd = self.jit_far
            P[k] = [src[0] + rs.randn() * sd * L, src[1] + rs.randn() * sd * L, 1.0]
        return P

    def transform(self, results):
        img = results["img"]
        H, W = img.shape[:2]
        m = np.zeros((H, W), np.uint8)
        tb = [float(v) for v in np.asarray(results["bbox"]).reshape(-1)[:4]]  # xyxy
        L = max(tb[2] - tb[0], tb[3] - tb[1], 2.0)
        if self.props is not None:
            P = self.props.get(int(results[self.key]))
            if P is not None and self.p_drop_prop > 0 and np.random.rand() < self.p_drop_prop:
                P = None
            if P is not None:
                P = P.copy()
                P[:, 2] = P[:, 2] >= self.score_thr
        elif self.anns:
            P = self.sample(results, L)
        else:
            P = None
        if P is not None and P[:, 2].any():
            r = max(2, int(round(0.025 * L)))
            pt = lambda k: (
                int(round(min(max(P[k, 0], -1e5), 1e5))),
                int(round(min(max(P[k, 1], -1e5), 1e5))),
            )
            for a, b in SKEL:
                if P[a, 2] > 0 and P[b, 2] > 0:
                    cv2.line(m, pt(a), pt(b), 40, max(1, r // 2))
            for k in range(17):
                if P[k, 2] > 0:
                    cv2.circle(m, pt(k), r, int(LEVEL[k]), -1)
        results["img"] = np.concatenate([img[:, :, ::-1], m[:, :, None]], axis=2)  # RGB + pose-proposal map
        return results
