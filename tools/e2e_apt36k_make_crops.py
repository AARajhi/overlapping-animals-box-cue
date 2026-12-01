"""Crops for the real-overlap end-to-end test: the target box is a detected box (not the ground truth).
For every detection with score >= THR (default 0.2): the unchanged crop ('ctrl') and the crop with neighbour-box dimming ('dim'),
where the neighbours are the other detections of the same frame (same rule as before: dimmed except inside the target's own box,
boxes with IoU >= 0.7 with the target skipped, 25% image + 75% grey, soft edge). Same crop geometry as apt36k_make_mask_test.py.
One "animal" per detection in the annotation file (image id = detection id; x0, y0, s map back to the frame). The keypoints stored there
are only placeholders for MMPose (those of the ground-truth animal the box matches at IoU >= 0.5, else one dummy point); scoring is done
separately against the real labels. No model, CPU only. Run from C:\\poseproj\\mmpose: python ../tools/e2e_apt36k_make_crops.py <tag>
Input: work_dirs/E2E_APT/dets/<tag>.json Output: data/apt36k_e2e/<tag>/images/{ctrl,dim}/<id>.jpg, annotations/e2e_test.json
"""

import json, os, sys, time
from collections import defaultdict
import cv2
import numpy as np

tag = sys.argv[1]
THR = float(os.environ.get("THR", "0.2"))
SRC = "data/apt36k_overlap"
OUT = os.environ.get("E2E_ROOT", "data/apt36k_e2e") + f"/{tag}"
DETS = os.environ.get("DETS", f"work_dirs/E2E_APT/dets/{tag}.json")
LIMIT = int(os.environ.get("LIMIT", "0"))
ann_f = f"{OUT}/annotations/e2e_test.json"
if os.path.exists(ann_f):
    print("already built:", ann_f)
    sys.exit(0)
gt = json.load(open(f"{SRC}/annotations/apt36k_overlap_test.json"))
G = defaultdict(list)
for x in gt["annotations"]:
    G[x["image_id"]].append(x)
D = defaultdict(list)
for x in json.load(open(DETS)):
    if x["score"] >= THR and x["bbox"][2] > 4 and x["bbox"][3] > 4:
        D[x["image_id"]].append(x)
for v in ("ctrl", "dim"):
    os.makedirs(f"{OUT}/images/{v}", exist_ok=True)
os.makedirs(f"{OUT}/annotations", exist_ok=True)
GREY = np.array([104, 116, 124], np.float32)
CAT0 = gt["categories"][0]["id"]
xyxy = lambda b: [b[0], b[1], b[0] + b[2], b[1] + b[3]]


def iou(b, c):
    ix = max(0, min(b[2], c[2]) - max(b[0], c[0]))
    iy = max(0, min(b[3], c[3]) - max(b[1], c[1]))
    i = ix * iy
    return i / ((b[2] - b[0]) * (b[3] - b[1]) + (c[2] - c[0]) * (c[3] - c[1]) - i + 1e-9)


O = dict(images=[], annotations=[], categories=gt["categories"])
nid = 0
t0 = time.time()
changed = 0
matched = 0
for n_im, im in enumerate(gt["images"]):
    dets = sorted(D.get(im["id"], []), key=lambda x: -x["score"])[:20]
    if not dets:
        continue
    if LIMIT and n_im >= LIMIT:
        break
    img = cv2.imread(f"{SRC}/images/{im['file_name']}")
    H, W = img.shape[:2]
    for t in dets:
        nid += 1
        bx, by_, bw, bh = t["bbox"]
        bx, by_ = max(0.0, bx), max(0.0, by_)
        bw, bh = min(bw, W - bx), min(bh, H - by_)
        tb = xyxy([bx, by_, bw, bh])
        S = 1.3 * max(bw, bh)
        cx, cy = bx + bw / 2, by_ + bh / 2
        x0, y0, x1, y1 = (
            int(max(0, np.floor(cx - S / 2))),
            int(max(0, np.floor(cy - S / 2))),
            int(min(W, np.ceil(cx + S / 2))),
            int(min(H, np.ceil(cy + S / 2))),
        )
        s = min(1.0, 512.0 / max(x1 - x0, y1 - y0))
        r = max(3, int(0.02 * max(bw, bh))) | 1
        keep = np.ones((H, W), np.uint8)
        for o in dets:
            ob = xyxy(o["bbox"])
            if o is not t and iou(tb, ob) < 0.7:
                keep[int(max(ob[1], 0)) : int(min(ob[3], H)), int(max(ob[0], 0)) : int(min(ob[2], W))] = 0
        keep[int(max(tb[1], 0)) : int(min(tb[3], H)), int(max(tb[0], 0)) : int(min(tb[2], W))] = 1
        c = img[y0:y1, x0:x1]
        k = keep[y0:y1, x0:x1]
        cd = c
        if not k.all():
            mm = cv2.GaussianBlur(k.astype(np.float32), (0, 0), max(1.0, r / 3))[:, :, None]
            changed += 1
            cd = np.clip(
                c.astype(np.float32) * (mm + (1 - mm) * 0.25) + GREY * (1 - mm) * 0.75, 0, 255
            ).astype(np.uint8)
        cw, ch = int(round((x1 - x0) * s)), int(round((y1 - y0) * s))
        for v, z in (("ctrl", c), ("dim", cd)):
            if z.shape[:2] != (ch, cw):
                z = cv2.resize(z, (cw, ch), interpolation=cv2.INTER_AREA)
            cv2.imwrite(f"{OUT}/images/{v}/{nid}.jpg", z, [cv2.IMWRITE_JPEG_QUALITY, 95])
        best = max(G[im["id"]], key=lambda g: iou(tb, xyxy(g["bbox"])), default=None)
        bi = iou(tb, xyxy(best["bbox"])) if best else 0.0
        if best is not None and bi >= 0.5:
            K = np.array(best["keypoints"], float).reshape(-1, 3)
            K[:, 0] = np.where(K[:, 2] > 0, (K[:, 0] - x0) * s, 0)
            K[:, 1] = np.where(K[:, 2] > 0, (K[:, 1] - y0) * s, 0)
            cat = best["category_id"]
            gid = best["id"]
            matched += 1
        else:
            K = np.zeros((17, 3))
            K[0] = [(cx - x0) * s, (cy - y0) * s, 2]
            cat = CAT0
            gid = -1
        O["images"].append(
            dict(
                id=nid,
                file_name=f"{nid}.jpg",
                width=cw,
                height=ch,
                orig_image_id=im["id"],
                x0=x0,
                y0=y0,
                s=s,
                det_score=t["score"],
                det_bbox=[bx, by_, bw, bh],
                gt_ann_id=gid,
                gt_iou=round(bi, 3),
            )
        )
        O["annotations"].append(
            dict(
                id=nid,
                image_id=nid,
                category_id=cat,
                iscrowd=0,
                area=bw * bh * s * s,
                num_keypoints=int((K[:, 2] > 0).sum()),
                bbox=[(bx - x0) * s, (by_ - y0) * s, bw * s, bh * s],
                keypoints=[round(float(v), 2) for v in K.ravel()],
            )
        )
    if n_im % 300 == 0:
        print(f'{n_im} / {len(gt["images"])} frames, {nid} crops, {time.time() - t0:.0f}s', flush=True)
json.dump(O, open(ann_f, "w"))
ng = len(gt["annotations"])
found = len({i["gt_ann_id"] for i in O["images"] if i["gt_ann_id"] >= 0})
print(
    f"DONE {tag}: {nid} crops (score >= {THR}); {changed} with something dimmed; {matched} boxes match a labelled animal; {found} of {ng} labelled animals found ({100 * found / ng:.1f}%)"
)
