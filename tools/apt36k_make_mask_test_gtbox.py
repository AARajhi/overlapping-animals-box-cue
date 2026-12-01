"""pilot B, box-only upper bound: 'gtbox_dim' = the without-seg version (yoebox_dim / ywbox_dim) but with
the ground-truth boxes of the other animals in the frame instead of detected boxes -> what a perfect herd detector would give.
Rule (same as apt36k_make_mask_test_openvocab.py): every other annotated animal's box (all annotated boxes of the frame,
also those without keypoints; boxes with IoU >= 0.7 with the target are skipped) is dimmed, except where it lies inside
the target's own box. No model, CPU only, resumable.
Run from C:\\poseproj\\mmpose (any env with OpenCV): python ../tools/apt36k_make_mask_test_gtbox.py [seconds_budget]
Output: data/apt36k_mask/images/gtbox_dim/<annid>.jpg
"""

import json, os, sys, time
from collections import defaultdict
import cv2
import numpy as np

OUT = os.environ.get("MASK_ROOT", "data/apt36k_mask")
SRC = "data/apt36k_overlap"
BUDGET = float(sys.argv[1]) if len(sys.argv) > 1 else 1e9
T0 = time.time()
gt = json.load(open(f"{SRC}/annotations/apt36k_overlap_test.json"))
by = defaultdict(list)
for x in gt["annotations"]:
    by[x["image_id"]].append(x)
ALL = defaultdict(list)
full = "data/ap10k_full/dataset/apt36k/apt36k_annotations.json"
src_boxes = (
    json.load(open(full))["annotations"] if os.path.exists(full) else gt["annotations"]
)  # all annotated boxes of the frame
for x in src_boxes:
    ALL[x["image_id"]].append((x["id"], x["bbox"]))
GEO = {i["id"]: i for i in json.load(open(f"{OUT}/annotations/apt36k_mask_test.json"))["images"]}
GREY = np.array([104, 116, 124], np.float32)
os.makedirs(f"{OUT}/images/gtbox_dim", exist_ok=True)


def iou(b, c):
    ix = max(0, min(b[2], c[2]) - max(b[0], c[0]))
    iy = max(0, min(b[3], c[3]) - max(b[1], c[1]))
    i = ix * iy
    return i / ((b[2] - b[0]) * (b[3] - b[1]) + (c[2] - c[0]) * (c[3] - c[1]) - i + 1e-9)


xyxy = lambda b: [b[0], b[1], b[0] + b[2], b[1] + b[3]]
have = lambda x: os.path.exists(f'{OUT}/images/gtbox_dim/{x["id"]}.jpg')
n = changed = 0
for im in gt["images"]:
    A = [x for x in by[im["id"]] if x["id"] in GEO and not have(x)]
    if not A:
        continue
    if time.time() - T0 > BUDGET:
        break
    img = cv2.imread(f"{SRC}/images/{im['file_name']}")
    H, W = img.shape[:2]
    for x in A:
        g = GEO[x["id"]]
        x0, y0, s = g["x0"], g["y0"], g["s"]
        x1, y1 = min(x0 + int(round(g["width"] / s)), W), min(y0 + int(round(g["height"] / s)), H)
        tb = xyxy(x["bbox"])
        r = max(3, int(0.02 * max(x["bbox"][2], x["bbox"][3]))) | 1
        keep = np.ones((H, W), np.uint8)
        for oid, ob in ALL[im["id"]]:
            ob = xyxy(ob)
            if oid != x["id"] and iou(tb, ob) < 0.7:
                keep[int(max(ob[1], 0)) : int(min(ob[3], H)), int(max(ob[0], 0)) : int(min(ob[2], W))] = 0
        keep[int(max(tb[1], 0)) : int(min(tb[3], H)), int(max(tb[0], 0)) : int(min(tb[2], W))] = 1
        c = img[y0:y1, x0:x1]
        k = keep[y0:y1, x0:x1]
        if not k.all():
            mm = cv2.GaussianBlur(k.astype(np.float32), (0, 0), max(1.0, r / 3))[:, :, None]
            changed += 1
            c = np.clip(
                c.astype(np.float32) * (mm + (1 - mm) * 0.25) + GREY * (1 - mm) * 0.75, 0, 255
            ).astype(np.uint8)
        if c.shape[:2] != (g["height"], g["width"]):
            c = cv2.resize(c, (g["width"], g["height"]), interpolation=cv2.INTER_AREA)
        cv2.imwrite(f'{OUT}/images/gtbox_dim/{x["id"]}.jpg', c, [cv2.IMWRITE_JPEG_QUALITY, 95])
        n += 1
left = sum(not have(x) for x in gt["annotations"] if x["id"] in GEO)
print(
    ("DONE" if left == 0 else f"PARTIAL ({left} left - run again)"),
    n,
    "new,",
    changed,
    "of them with something dimmed;",
    f"{time.time() - T0:.0f}s",
)
