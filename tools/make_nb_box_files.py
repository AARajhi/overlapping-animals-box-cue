"""Neighbour-box files for the box channel of N11b. json {crop image_id: [[x, y, w, h], ...]} in crop coordinates
(x' = (x - x0) * s), as read by NeighbourBoxChannel(box_file=...). Same detection rule as the dimmed crops: score >= 0.2.
  e2e : APT-36K end-to-end crops of detector <tag> (target = a detection); neighbours = the other detections of the frame (top 20)
  aptv2: APTv2 crops (target = labelled animal); neighbours = other labelled animals (gt) or D1 detections (d1)
CPU. Run from C:\\poseproj\\mmpose: python ../tools/make_nb_box_files.py
"""

import json, os
from collections import defaultdict

THR = 0.2


def crop(b, im):
    s = im["s"]
    return [(b[0] - im["x0"]) * s, (b[1] - im["y0"]) * s, b[2] * s, b[3] * s]


def dets(f):
    D = defaultdict(list)
    for x in json.load(open(f)):
        if x["score"] >= THR and x["bbox"][2] > 4 and x["bbox"][3] > 4:
            D[x["image_id"]].append(x)
    return {k: sorted(v, key=lambda x: -x["score"])[:20] for k, v in D.items()}


for tag in os.environ.get("E2E_TAGS", "D2").split(","):
    E = json.load(open(f"data/apt36k_e2e/{tag}/annotations/e2e_test.json"))
    D = dets(f"work_dirs/E2E_APT/dets/{tag}.json")
    out = {}
    for im in E["images"]:
        out[str(im["id"])] = [
            crop(x["bbox"], im)
            for x in D.get(im["orig_image_id"], [])
            if [round(v, 3) for v in x["bbox"]] != [round(v, 3) for v in im["det_bbox"]]
        ]
    json.dump(out, open(f"data/apt36k_e2e/{tag}/annotations/nb_boxes_{tag.lower()}.json", "w"))
    print(tag, len(out), "crops,", sum(map(len, out.values())), "neighbour boxes")
M = json.load(open("data/aptv2_mask/annotations/aptv2_mask_test.json"))
G = json.load(open("data/aptv2_overlap/annotations/aptv2_overlap_test.json"))
byf = defaultdict(list)
for a in G["annotations"]:
    byf[a["image_id"]].append(a)
D = dets("work_dirs/E2E_APT/dets/APTV2_D1.json")
gto, d1o = {}, {}
for im in M["images"]:
    gto[str(im["id"])] = [crop(a["bbox"], im) for a in byf[im["orig_image_id"]] if a["id"] != im["id"]]
    d1o[str(im["id"])] = [
        crop(x["bbox"], im) for x in D.get(im["orig_image_id"], [])
    ]  # the target's own detection is removed by iou_skip 0.7, as in d1box_dim
json.dump(gto, open("data/aptv2_mask/annotations/nb_boxes_gt.json", "w"))
json.dump(d1o, open("data/aptv2_mask/annotations/nb_boxes_d1.json", "w"))
print(
    "aptv2",
    len(gto),
    "crops; gt boxes",
    sum(map(len, gto.values())),
    "; d1 boxes",
    sum(map(len, d1o.values())),
)
