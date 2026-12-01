"""Crops for the APTv2 real-overlap test. Same geometry and dimming rule as the APT-36K crops
(apt36k_make_mask_test.py / apt36k_make_mask_test_gtbox.py): square of side 1.3 x longer box side, longer side <= 512 px, jpeg 95.
Versions (target box = ground truth, as in the APT-36K analysis):
  ctrl unchanged crop
  gtbox_dim the other annotated boxes of the frame are dimmed (upper bound for a perfect detector)
  d1box_dim the boxes detected by our occlusion-aware YOLO (D1, score >= 0.2) are dimmed - the realistic version; only if the detection file exists
Dimming: 25% image + 75% grey, soft edge, never inside the target's own box; boxes with IoU >= 0.7 with the target are skipped.
No model, CPU only, resumable. Run from C:\\poseproj\\mmpose: python ../tools/aptv2_make_crops.py
Output: data/aptv2_mask/images/<version>/<annid>.jpg, data/aptv2_mask/annotations/aptv2_mask_test.json (image id = annotation id; x0, y0, s map back)
"""

import json, os, sys, time
from collections import defaultdict
import cv2
import numpy as np

SRC = os.environ.get("SRC", "data/aptv2_overlap")
GTJ = os.environ.get("GT_JSON", "aptv2_overlap_test.json")
ALLB = os.environ.get("ALLBOX", "aptv2_all_boxes.json")
OUT = os.environ.get("OUT", "data/aptv2_mask")
ANN_NAME = os.environ.get("ANN_NAME", "aptv2_mask_test.json")
DETS = os.environ.get("DETS", "work_dirs/E2E_APT/dets/APTV2_D1.json")
THR = float(os.environ.get("THR", "0.2"))
LIMIT = int(os.environ.get("LIMIT", "0"))
T0 = time.time()
gt = json.load(open(f"{SRC}/annotations/{GTJ}"))
by = defaultdict(list)
for x in gt["annotations"]:
    by[x["image_id"]].append(x)
fb = f"{SRC}/annotations/{ALLB}"
ALL = (
    {int(k): v for k, v in json.load(open(fb)).items()}
    if os.path.exists(fb)
    else {i: [[x["id"], x["bbox"]] for x in L] for i, L in by.items()}
)
D = defaultdict(list)
VARS = ["ctrl", "gtbox_dim"]
if os.path.exists(DETS):
    VARS.append("d1box_dim")
    for x in json.load(open(DETS)):
        if x["score"] >= THR:
            D[x["image_id"]].append(x["bbox"])
for v in VARS:
    os.makedirs(f"{OUT}/images/{v}", exist_ok=True)
os.makedirs(f"{OUT}/annotations", exist_ok=True)
GREY = np.array([104, 116, 124], np.float32)
xyxy = lambda b: [b[0], b[1], b[0] + b[2], b[1] + b[3]]


def iou(b, c):
    ix = max(0, min(b[2], c[2]) - max(b[0], c[0]))
    iy = max(0, min(b[3], c[3]) - max(b[1], c[1]))
    i = ix * iy
    return i / ((b[2] - b[0]) * (b[3] - b[1]) + (c[2] - c[0]) * (c[3] - c[1]) - i + 1e-9)


O = dict(images=[], annotations=[], categories=gt["categories"])
n = 0
ch_ = defaultdict(int)
for n_im, im in enumerate(gt["images"]):
    if LIMIT and n_im >= LIMIT:
        break
    A = by[im["id"]]
    W, H = im["width"], im["height"]
    img = None
    for x in A:
        bx, by_, bw, bh = x["bbox"]
        S = 1.3 * max(bw, bh)
        cx, cy = bx + bw / 2, by_ + bh / 2
        tb = xyxy(x["bbox"])
        x0, y0, x1, y1 = (
            int(max(0, np.floor(cx - S / 2))),
            int(max(0, np.floor(cy - S / 2))),
            int(min(W, np.ceil(cx + S / 2))),
            int(min(H, np.ceil(cy + S / 2))),
        )
        s = min(1.0, 512.0 / max(x1 - x0, y1 - y0))
        r = max(3, int(0.02 * max(bw, bh))) | 1
        cw, ch = int(round((x1 - x0) * s)), int(round((y1 - y0) * s))
        K = np.array(x["keypoints"], float).reshape(-1, 3)
        K[:, 0] = np.where(K[:, 2] > 0, (K[:, 0] - x0) * s, 0)
        K[:, 1] = np.where(K[:, 2] > 0, (K[:, 1] - y0) * s, 0)
        O["images"].append(
            dict(
                id=x["id"],
                file_name=f'{x["id"]}.jpg',
                width=cw,
                height=ch,
                video_id=x["video_id"],
                orig_image_id=im["id"],
                x0=x0,
                y0=y0,
                s=s,
            )
        )
        O["annotations"].append(
            dict(
                id=x["id"],
                image_id=x["id"],
                category_id=x["category_id"],
                iscrowd=0,
                area=x.get("area", bw * bh) * s * s,
                num_keypoints=int((K[:, 2] > 0).sum()),
                bbox=[(bx - x0) * s, (by_ - y0) * s, bw * s, bh * s],
                keypoints=[round(float(v), 2) for v in K.ravel()],
                maxiou=x["maxiou"],
                video_id=x["video_id"],
            )
        )
        if all(os.path.exists(f'{OUT}/images/{v}/{x["id"]}.jpg') for v in VARS):
            continue
        if img is None:
            fp_ = f"{SRC}/images/{im['file_name']}"  # 16 Nov: np.fromfile + imdecode - cv2.imread fails on Windows for non-ascii folder names (APTv2 has Chinese clip names)
            img = cv2.imdecode(np.fromfile(fp_, np.uint8), cv2.IMREAD_COLOR) if os.path.exists(fp_) else None
            if img is None:
                print("cannot read", ascii(im["file_name"]))
                break
            H, W = img.shape[:2]
        c = img[y0:y1, x0:x1]
        n += 1
        for v in VARS:
            z = c
            if v != "ctrl":
                keep = np.ones((H, W), np.uint8)
                boxes = (
                    [b for i, b in ALL.get(im["id"], []) if i != x["id"]]
                    if v == "gtbox_dim"
                    else D.get(im["id"], [])
                )
                for ob in boxes:
                    ob = xyxy(ob)
                    if iou(tb, ob) < 0.7:
                        keep[
                            int(max(ob[1], 0)) : int(min(ob[3], H)), int(max(ob[0], 0)) : int(min(ob[2], W))
                        ] = 0
                keep[int(max(tb[1], 0)) : int(min(tb[3], H)), int(max(tb[0], 0)) : int(min(tb[2], W))] = 1
                k = keep[y0:y1, x0:x1]
                if not k.all():
                    mm = cv2.GaussianBlur(k.astype(np.float32), (0, 0), max(1.0, r / 3))[:, :, None]
                    ch_[v] += 1
                    z = np.clip(
                        c.astype(np.float32) * (mm + (1 - mm) * 0.25) + GREY * (1 - mm) * 0.75, 0, 255
                    ).astype(np.uint8)
            if z.shape[:2] != (ch, cw):
                z = cv2.resize(z, (cw, ch), interpolation=cv2.INTER_AREA)
            cv2.imwrite(f'{OUT}/images/{v}/{x["id"]}.jpg', z, [cv2.IMWRITE_JPEG_QUALITY, 95])
    if n_im % 300 == 0:
        print(f'{n_im} / {len(gt["images"])} frames, {n} new crops, {time.time() - T0:.0f}s', flush=True)
json.dump(O, open(f"{OUT}/annotations/{ANN_NAME}", "w"))
print(
    f'DONE: {len(O["annotations"])} animals, {n} new crops, versions {VARS}, crops with something dimmed {dict(ch_)}, {time.time() - T0:.0f}s'
)
