"""APT-36K real-overlap test set.
Real animal-animal occlusion on a second dataset: video frames of APT-36K in which an annotated animal's box overlaps
another animal's box (MaxIoU > 0.1, same OCHuman-style rule as eval_real_overlap.py on AP-10K, where only 190 test
animals pass 0.3). Same 17 keypoints in the same order as AP-10K; no model in this project has seen APT-36K.
The local APT-36k.zip is a truncated download (no central directory; 26,698 of 35,483 frames; folders 3cat, 4hourse,
5rabbit, 6pig, 7chimpanzee, 8monkey, 9orangutan and most of 30sheep are missing), so files are read by walking the
local file headers. 23 of 30 species are covered.
MaxIoU is computed against ALL annotated boxes in the frame (also boxes without keypoints); only animals with at least
one labelled keypoint are written. Every animal of a selected frame is kept, so animals with MaxIoU <= 0.1 in the same
frames are the 'not overlapping' reference group.
Run (CPU, resumable) from C:\\poseproj\\mmpose: python ../tools/apt36k_build_overlap_test.py [seconds_budget]
Output: data/apt36k_overlap/images/<species>/<clip>/frameN.jpg, data/apt36k_overlap/annotations/apt36k_overlap_test.json
"""

import json, os, pickle, struct, sys, time, zlib
from collections import defaultdict

SRC = "data/ap10k_full/dataset/apt36k"
ZIP = os.path.join(SRC, "APT-36k.zip")
OUT = "data/apt36k_overlap"
BUDGET = float(sys.argv[1]) if len(sys.argv) > 1 else 1e9
T0 = time.time()
os.makedirs(os.path.join(OUT, "annotations"), exist_ok=True)
IDX = os.path.join(OUT, "zip_index.pkl")
if os.path.exists(IDX):
    idx = pickle.load(open(IDX, "rb"))
else:
    idx = {}
    sz = os.path.getsize(ZIP)
    off = 0
    with open(ZIP, "rb") as f:
        while off + 30 <= sz:
            f.seek(off)
            h = f.read(30)
            if h[:4] != b"PK\x03\x04":
                break
            _, flag, meth, _, _, _, cs, us, nl, el = struct.unpack("<HHHHHIIIHH", h[4:])
            name = f.read(nl).decode("utf8", "replace")
            data = off + 30 + nl + el
            if flag & 8 or cs == 0xFFFFFFFF or data + cs > sz:
                break
            if not name.endswith("/"):
                idx[name] = (data, cs, meth)
            off = data + cs
    pickle.dump(idx, open(IDX, "wb"))
    print("indexed", len(idx), "files in the zip", flush=True)
d = json.load(open(os.path.join(SRC, "apt36k_annotations.json")))


def norm(p):
    p = p.replace("\\", "/")
    return p[p.index("AP-36k") :]


def iou(a, b):
    ix = max(0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    i = ix * iy
    return i / (a[2] * a[3] + b[2] * b[3] - i + 1e-9)


by = defaultdict(list)
for a in d["annotations"]:
    by[a["image_id"]].append(a)
imgs, anns = [], []
for im in d["images"]:
    n = norm(im["file_name"])
    if n not in idx:
        continue
    L = by.get(im["id"], [])
    keep = []
    for a in L:
        if a.get("num_keypoints", 0) <= 0 or a["bbox"][2] <= 1 or a["bbox"][3] <= 1:
            continue
        b = dict(a)
        b["maxiou"] = round(max([iou(a["bbox"], o["bbox"]) for o in L if o is not a] or [0.0]), 4)
        b["iscrowd"] = 0
        b.pop("is_crowd", None)
        keep.append(b)
    if not keep or max(b["maxiou"] for b in keep) <= 0.1:
        continue
    rel = n.split("/", 1)[1]  # <species>/<clip>/frameN.jpg
    imgs.append(
        dict(
            id=im["id"],
            file_name=rel,
            width=im["width"],
            height=im["height"],
            video_id=im["video_id"],
            zip_name=n,
        )
    )
    anns += keep
out = dict(info=d.get("info", {}), licenses=[], categories=d["categories"], images=imgs, annotations=anns)
json.dump(out, open(os.path.join(OUT, "annotations", "apt36k_overlap_test.json"), "w"))
g = lambda t: sum(a["maxiou"] > t for a in anns)
print(
    f'frames {len(imgs)}  animals {len(anns)}  videos {len({i["video_id"] for i in imgs})}  MaxIoU>0.1 {g(0.1)}  >0.3 {g(0.3)}  >0.5 {g(0.5)}  <=0.1 {len(anns) - g(0.1)}',
    flush=True,
)
done = 0
todo = 0
with open(ZIP, "rb") as f:
    for im in imgs:
        dst = os.path.join(OUT, "images", im["file_name"])
        data, cs, meth = idx[im["zip_name"]]
        if os.path.exists(dst) and os.path.getsize(dst) > 0:
            done += 1
            continue
        if time.time() - T0 > BUDGET:
            todo += 1
            continue
        f.seek(data)
        raw = f.read(cs)
        raw = zlib.decompress(raw, -15) if meth == 8 else raw
        assert raw[:2] == b"\xff\xd8", im["zip_name"]
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        with open(dst + ".part", "wb") as o:
            o.write(raw)
        os.replace(dst + ".part", dst)
        done += 1
print(
    f"images extracted {done} / {len(imgs)}" + (f"  ({todo} left - run again)" if todo else "  COMPLETE"),
    flush=True,
)
