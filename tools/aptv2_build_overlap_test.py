"""APTv2 real-overlap test set - second dataset for the overlap analysis, all 30 species (APT-36K set: 23).
Same rule as apt36k_build_overlap_test.py: frames in which an annotated animal's box overlaps another annotated box (MaxIoU > 0.1;
MaxIoU against ALL annotated boxes of the frame, also boxes without keypoints); only animals with >= 1 labelled keypoint are written;
every animal of a selected frame is kept (those with MaxIoU <= 0.1 are the 'not overlapping' reference).
Splits used: the official val and test splits of APTv2 (no model of this project has seen any APTv2 / APT-36K image).
APTv2 contains the APT-36K clips; each frame gets in_apt36k = True if its clip (species/clip folder) is in our APT-36K overlap set,
so results can also be given for clips that are new. Same 17 keypoints in the AP-10K order.
CPU, resumable. Run from C:\\poseproj\\mmpose: python ../tools/aptv2_build_overlap_test.py
Input: D:/datasets/APTv2_annotations/APTv2/annotations/{val,test}_annotations.json, D:/datasets/APTv2/APTv2/data/<easy|hard>/<species>/<clip>/nnnn.jpg
Output: data/aptv2_overlap/images/..., data/aptv2_overlap/annotations/aptv2_overlap_test.json, aptv2_all_boxes.json
"""

import json, os, shutil, sys
from collections import defaultdict

ANN = os.environ.get("APTV2_ANN", "D:/datasets/APTv2_annotations/APTv2/annotations")
IMG = os.environ.get("APTV2_IMG", "D:/datasets/APTv2/APTv2/data")
OUT = os.environ.get("OUT", "data/aptv2_overlap")
SPLITS = os.environ.get("SPLITS", "val,test").split(",")
DRY = os.environ.get("DRY") == "1"


def iou(a, b):
    ix = max(0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    i = ix * iy
    return i / (a[2] * a[3] + b[2] * b[3] - i + 1e-9)


old = "data/apt36k_overlap/annotations/apt36k_overlap_test.json"
OLD = (
    {"/".join(i["file_name"].split("/")[:2]) for i in json.load(open(old))["images"]}
    if os.path.exists(old)
    else set()
)
imgs, anns, allb, cats, seen_img, seen_ann = [], [], {}, None, set(), set()
for sp in SPLITS:
    d = json.load(open(f"{ANN}/{sp}_annotations.json"))
    cats = d["categories"]
    by = defaultdict(list)
    for a in d["annotations"]:
        by[a["image_id"]].append(a)
    for im in d["images"]:
        L = [a for a in by.get(im["id"], []) if a["bbox"][2] > 1 and a["bbox"][3] > 1]
        keep = []
        for a in L:
            if a.get("num_keypoints", 0) <= 0:
                continue
            b = dict(a)
            b["maxiou"] = round(max([iou(a["bbox"], o["bbox"]) for o in L if o is not a] or [0.0]), 4)
            b["iscrowd"] = int(a.get("is_crowd", a.get("iscrowd", 0)))
            b["split"] = sp
            keep.append(b)
        if not keep or max(b["maxiou"] for b in keep) <= 0.1:
            continue
        assert im["id"] not in seen_img and not (
            seen_ann & {b["id"] for b in keep}
        ), "ids repeat between splits"
        seen_img.add(im["id"])
        seen_ann |= {b["id"] for b in keep}
        clip = "/".join(im["file_name"].split("/")[1:3])
        imgs.append(
            dict(
                id=im["id"],
                file_name=im["file_name"],
                width=im["width"],
                height=im["height"],
                video_id=im["video_id"],
                split=sp,
                clip=clip,
                in_apt36k=clip in OLD,
            )
        )
        anns += keep
        allb[str(im["id"])] = [[a["id"], a["bbox"]] for a in L]
g = lambda t, S=anns: sum(a["maxiou"] > t for a in S)
new = {i["id"] for i in imgs if not i["in_apt36k"]}
A2 = [a for a in anns if a["image_id"] in new]
print(
    f'frames {len(imgs)}  animals {len(anns)}  videos {len({i["video_id"] for i in imgs})}  MaxIoU>0.1 {g(0.1)}  >0.3 {g(0.3)}  >0.5 {g(0.5)}  <=0.1 {len(anns) - g(0.1)}',
    flush=True,
)
print(
    f"of these in clips NOT in our APT-36K set: frames {len(new)}  animals {len(A2)}  MaxIoU>0.3 {g(0.3, A2)}  >0.5 {g(0.5, A2)}",
    flush=True,
)
if DRY:
    sys.exit(0)
os.makedirs(f"{OUT}/annotations", exist_ok=True)
n = miss = 0
for k, im in enumerate(imgs):
    dst = f"{OUT}/images/{im['file_name']}"
    if not os.path.exists(dst):
        src = f"{IMG}/{im['file_name']}"
        if not os.path.exists(src):
            miss += 1
            continue
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copyfile(src, dst)
        n += 1
    if k % 500 == 0:
        print(f"{k} / {len(imgs)} frames copied", flush=True)
have = {i["id"] for i in imgs if os.path.exists(f"{OUT}/images/{i['file_name']}")}
json.dump(
    dict(
        info="APTv2 real-overlap test set (val + test), built 15 Nov 2026",
        categories=cats,
        images=[i for i in imgs if i["id"] in have],
        annotations=[a for a in anns if a["image_id"] in have],
    ),
    open(f"{OUT}/annotations/aptv2_overlap_test.json", "w"),
)
json.dump(
    {k: v for k, v in allb.items() if int(k) in have}, open(f"{OUT}/annotations/aptv2_all_boxes.json", "w")
)
print(
    f"DONE: {n} frames copied now, {miss} source frames missing, {len(have)} frames in the set -> {OUT}/annotations/aptv2_overlap_test.json"
)
