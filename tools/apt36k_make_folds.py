"""two-fold cross-validation over the APT-36K overlap test set.
The 323 clips are grouped by source video (species folder + video number parsed from the clip name; clips of one video never split),
the groups are assigned to fold A or B within each species, largest first, to the fold with fewer animals above overlap 0.3 (deterministic).
Writes records/apt36k_folds_1127.json (clip -> fold, counts) and two training files = AP-10K train split 1 + all animals of one fold:
data/ap10k/annotations/ap10k-train-split1_plus_apt36k{A,B}.json (file names relative to data/, APT ids + 10,000,000, APT category_id 1).
A model trained with fold A is evaluated on fold B only, and vice versa. APTv2 stays fully held out for both.
Run from C:\\poseproj\\mmpose: python ../tools/apt36k_make_folds.py"""

import json, re
from collections import defaultdict

g = json.load(open("data/apt36k_overlap/annotations/apt36k_overlap_test.json"))
a = json.load(open("data/ap10k/annotations/ap10k-train-split1.json"))
IM = {i["id"]: i for i in g["images"]}
clip = lambda i: "/".join(IM[i]["file_name"].split("/")[:2])


def video(c):
    sp, n = c.split("/")
    m = re.match(r"(?:video|v)(\d+)", n)
    return (
        sp + "/" + (("v" + m.group(1)) if m else n)
    )  # 'clipN' folders have no video number: each is its own group


grp = defaultdict(lambda: [0, 0, set()])
for x in g["annotations"]:
    c = clip(x["image_id"])
    v = video(c)
    grp[v][0] += x["maxiou"] > 0.3
    grp[v][1] += 1
    grp[v][2].add(c)
fold = {}
tot = {"A": 0, "B": 0}
bysp = defaultdict(list)
for v, (n3, n, cs) in grp.items():
    bysp[v.split("/")[0]].append((-n3, -n, v))
for sp in sorted(bysp):
    for n3, n, v in sorted(bysp[sp]):
        f = "A" if tot["A"] <= tot["B"] else "B"
        tot[f] += -n3 + 1e-3 * -n
        for c in grp[v][2]:
            fold[c] = f
cnt = {
    f: dict(
        clips=sum(1 for c in fold if fold[c] == f),
        videos=sum(1 for v in grp if fold[next(iter(grp[v][2]))] == f),
        animals=0,
        over03=0,
        over05=0,
        species=set(),
    )
    for f in "AB"
}
for x in g["annotations"]:
    f = fold[clip(x["image_id"])]
    cnt[f]["animals"] += 1
    cnt[f]["over03"] += x["maxiou"] > 0.3
    cnt[f]["over05"] += x["maxiou"] > 0.5
    cnt[f]["species"].add(clip(x["image_id"]).split("/")[0])
for f in "AB":
    cnt[f]["species"] = len(cnt[f]["species"])
json.dump(
    dict(fold=fold, counts=cnt, ann_fold={str(x["id"]): fold[clip(x["image_id"])] for x in g["annotations"]}),
    open("../records/apt36k_folds_1127.json", "w"),
    indent=0,
)
print(cnt)
OFF = 10_000_000
assert max(i["id"] for i in a["images"]) < OFF and max(x["id"] for x in a["annotations"]) < OFF
for f in "AB":
    ims = [dict(i, file_name="ap10k/data/" + i["file_name"]) for i in a["images"]]
    ans = list(a["annotations"])
    keep = {i["id"] for i in g["images"] if fold["/".join(i["file_name"].split("/")[:2])] == f}
    ims += [
        dict(
            id=i["id"] + OFF,
            file_name="apt36k_overlap/images/" + i["file_name"],
            width=i["width"],
            height=i["height"],
        )
        for i in g["images"]
        if i["id"] in keep
    ]
    ans += [
        dict(
            id=x["id"] + OFF,
            image_id=x["image_id"] + OFF,
            category_id=1,
            bbox=x["bbox"],
            area=x["area"],
            iscrowd=0,
            num_keypoints=x["num_keypoints"],
            keypoints=x["keypoints"],
        )
        for x in g["annotations"]
        if x["image_id"] in keep
    ]
    out = dict(
        info=a.get("info", {}),
        licenses=a.get("licenses", []),
        images=ims,
        annotations=ans,
        categories=a["categories"],
    )
    json.dump(out, open(f"data/ap10k/annotations/ap10k-train-split1_plus_apt36k{f}.json", "w"))
    print(f, len(ims), "images", len(ans), "animals")
