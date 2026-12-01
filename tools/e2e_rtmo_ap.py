"""RTMO-s (O01r) on the APT-36K overlap test with the same AP protocol as e2e_apt36k_eval_cmp.py:
class-agnostic keypoint AP, AP-10K sigmas, all labelled animals of the 3,345 frames; and with only animals of overlap > 0.3 / > 0.5 counted.
Run from C:\\poseproj\\mmpose (CPU): python ../tools/e2e_rtmo_ap.py [preds.json]"""

import contextlib, io, json, sys
import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

SIG = np.array(
    [
        0.025,
        0.025,
        0.026,
        0.035,
        0.035,
        0.079,
        0.072,
        0.062,
        0.079,
        0.072,
        0.062,
        0.107,
        0.087,
        0.089,
        0.107,
        0.087,
        0.089,
    ]
)
GT = json.load(open("data/apt36k_overlap/annotations/apt36k_overlap_test.json"))
pf = sys.argv[1] if len(sys.argv) > 1 else "work_dirs/E2E_APT/RTMO/O01r/preds.keypoints.json"
P = json.load(open(pf))
ids = {i["id"] for i in GT["images"]}
print(
    "preds",
    len(P),
    "keys",
    sorted(P[0].keys()),
    "images with preds",
    len({p["image_id"] for p in P}),
    "of",
    len(ids),
    "unknown ids",
    sum(p["image_id"] not in ids for p in P),
)
P = [dict(image_id=p["image_id"], category_id=1, keypoints=p["keypoints"], score=p["score"]) for p in P]
for sub in (None, 0.3, 0.5):
    g = json.loads(json.dumps(GT))
    for a in g["annotations"]:
        a["category_id"] = 1
        a["iscrowd"] = 0 if sub is None or a["maxiou"] > sub else 1
    g["categories"] = [{"id": 1, "name": "animal"}]
    with contextlib.redirect_stdout(io.StringIO()):
        c = COCO()
        c.dataset = g
        c.createIndex()
        ev = COCOeval(c, c.loadRes(P), "keypoints")
        ev.params.kpt_oks_sigmas = SIG
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    print(
        "subset",
        sub,
        "n",
        sum(a["iscrowd"] == 0 for a in g["annotations"]),
        "AP %.1f AP50 %.1f AP75 %.1f AR %.1f" % tuple(100 * ev.stats[i] for i in (0, 1, 2, 5)),
    )
