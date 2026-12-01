"""pose-proposal files for the BUCTD-style model B01. CPU, seconds.
Proposals = poses predicted by our RTMO-s (O01A, 200 epochs) on the original frames.
  tb <mask_root> <rtmo_preds> annotated-target-box test sets (one crop per labelled animal, e.g. data/apt36k_mask): for every crop the RTMO
                                detection whose box matches the animal's annotated box best (IoU >= 0.5); none -> no entry (empty map).
                                Output: <mask_root>/annotations/props_rtmo_O01A.json {crop image id: [[x, y, score] x 17]} in crop coordinates.
  e2e <e2e_root> <rtmo_preds> pipeline crops made by e2e_apt36k_make_crops.py from the RTMO detections: the proposal of a crop is the pose of
                                its own detection. Output: <e2e_root>/annotations/props.json and nb_boxes_rtmo.json (the other detections
                                of the frame in crop coordinates, for the neighbour-box model).
Run from C:\\poseproj\\mmpose: python ../tools/pose_proposal_make.py tb data/apt36k_mask work_dirs/E2E_APT/RTMO/O01A/preds.keypoints.json
"""

import json, sys
from collections import defaultdict
import numpy as np

mode, root, pf = sys.argv[1:4]
P = defaultdict(list)  # mode 'ann' takes a 4th argument (output file)
for p in json.load(open(pf)):
    P[p["image_id"]].append(p)


def iou(a, b):
    ix = max(0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    i = ix * iy
    return i / (a[2] * a[3] + b[2] * b[3] - i + 1e-9)


def to_crop(k, im):
    k = np.array(k, float).reshape(-1, 3).copy()
    k[:, 0] = (k[:, 0] - im["x0"]) * im["s"]
    k[:, 1] = (k[:, 1] - im["y0"]) * im["s"]
    return [[round(float(v), 2) for v in r] for r in k]


if mode == "ann":
    # ann <annotation json> <rtmo_preds> <out json>: original images; {annotation id: pose of the RTMO detection that matches its box best (IoU >= 0.5)}
    g = json.load(open(root))
    out = {}
    n = 0
    for a in g["annotations"]:
        if a["bbox"][2] <= 1 or a["bbox"][3] <= 1:
            continue
        n += 1
        best, bi = None, 0.5
        for p in P.get(a["image_id"], []):
            v = iou(a["bbox"], p["bbox"])
            if v >= bi:
                best, bi = p, v
        if best is not None:
            out[str(a["id"])] = [
                [round(float(v), 2) for v in r] for r in np.array(best["keypoints"], float).reshape(-1, 3)
            ]
    json.dump(out, open(sys.argv[4], "w"))
    print(f"{sys.argv[4]}: {len(out)} of {n} annotated animals have a proposal ({100 * len(out) / n:.1f}%)")
elif mode == "tb":
    import glob

    f = [x for x in glob.glob(f"{root}/annotations/*_mask_test.json")][0]
    g = json.load(open(f))
    I = {i["id"]: i for i in g["images"]}
    out = {}
    n = 0
    for a in g["annotations"]:
        im = I[a["image_id"]]
        n += 1
        b = a["bbox"]
        ob = [b[0] / im["s"] + im["x0"], b[1] / im["s"] + im["y0"], b[2] / im["s"], b[3] / im["s"]]
        best, bi = None, 0.5
        for p in P.get(im["orig_image_id"], []):
            v = iou(ob, p["bbox"])
            if v >= bi:
                best, bi = p, v
        if best is not None:
            out[str(im["id"])] = to_crop(best["keypoints"], im)
    of = f"{root}/annotations/props_rtmo_O01A.json"
    json.dump(out, open(of, "w"))
    print(
        f"{of}: {len(out)} of {n} crops have a proposal ({100 * len(out) / n:.1f}%); frames with RTMO predictions: {len(P)}"
    )
else:
    g = json.load(open(f"{root}/annotations/e2e_test.json"))
    out = {}
    nb = {}
    byf = defaultdict(list)
    miss = 0
    for im in g["images"]:
        byf[im["orig_image_id"]].append(im)
    for im in g["images"]:
        c = [p for p in P.get(im["orig_image_id"], []) if abs(p["score"] - im["det_score"]) < 1e-9]
        if len(c) > 1:
            c = sorted(c, key=lambda p: -iou(im["det_bbox"], p["bbox"]))
        if c:
            out[str(im["id"])] = to_crop(c[0]["keypoints"], im)
        else:
            miss += 1
        nb[str(im["id"])] = [
            [
                round((o["det_bbox"][0] - im["x0"]) * im["s"], 2),
                round((o["det_bbox"][1] - im["y0"]) * im["s"], 2),
                round(o["det_bbox"][2] * im["s"], 2),
                round(o["det_bbox"][3] * im["s"], 2),
            ]
            for o in byf[im["orig_image_id"]]
            if o["id"] != im["id"]
        ]
    json.dump(out, open(f"{root}/annotations/props.json", "w"))
    json.dump(nb, open(f"{root}/annotations/nb_boxes_rtmo.json", "w"))
    print(
        f'{root}: {len(out)} of {len(g["images"])} crops have their proposal (not found: {miss}); neighbour boxes per crop: {np.mean([len(v) for v in nb.values()]):.2f}'
    )
