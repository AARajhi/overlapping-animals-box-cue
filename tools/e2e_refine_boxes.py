"""Self-correction loop for the end-to-end test: pose -> tighter target box -> pose again. No training.
For each end-to-end crop (target box = a detection), the box is replaced by a box built from the model's own first-pass keypoints:
the tight box around the keypoints with score >= 0.3 (at least 6 of them, else the detection box is kept), enlarged by the median
margins between the keypoint hull and the annotated box in AP-10K train (left / right 0.13 of the hull width, top 0.24 and bottom 0.10
of its height; measured 21 Nov, 5,051 animals with >= 10 keypoints). The crop image is unchanged; the annotation's bbox changes, so the
second pass crops around the refined box and (own-box model) draws the refined box in the map.
Run from C:\\poseproj\\mmpose: python ../tools/e2e_refine_boxes.py <src_version> <out_suffix> <model> [<model> ...]
  reads work_dirs/E2E_APT/D2/<src_version>/<model>/preds.keypoints.json and data/apt36k_e2e/D2/annotations/e2e_test.json
  writes data/apt36k_e2e/D2/annotations/e2e_test_<out_suffix>_<model>.json
"""

import json, sys
import numpy as np

src, suf, models = sys.argv[1], sys.argv[2], sys.argv[3:]
TAG = "D2"
THR, NMIN = 0.3, 6
ML, MR, MT, MB = 0.13, 0.13, 0.24, 0.10
E = json.load(open(f"data/apt36k_e2e/{TAG}/annotations/e2e_test.json"))
SZ = {i["id"]: (i["width"], i["height"]) for i in E["images"]}
for m in models:
    P = {
        p["image_id"]: np.array(p["keypoints"], float).reshape(-1, 3)
        for p in json.load(open(f"work_dirs/E2E_APT/{TAG}/{src}/{m}/preds.keypoints.json"))
    }
    out = json.loads(json.dumps(E))
    n = 0
    ch = []
    for a in out["annotations"]:
        k = P.get(a["image_id"])
        if k is None:
            continue
        v = k[:, 2] >= THR
        if v.sum() < NMIN:
            continue
        x0, y0, x1, y1 = k[v, 0].min(), k[v, 1].min(), k[v, 0].max(), k[v, 1].max()
        w, h = x1 - x0, y1 - y0
        if w < 4 or h < 4:
            continue
        W, H = SZ[a["image_id"]]
        nx0, ny0, nx1, ny1 = (
            max(0.0, x0 - ML * w),
            max(0.0, y0 - MT * h),
            min(float(W), x1 + MR * w),
            min(float(H), y1 + MB * h),
        )
        ob = a["bbox"]
        ix = max(0, min(ob[0] + ob[2], nx1) - max(ob[0], nx0))
        iy = max(0, min(ob[1] + ob[3], ny1) - max(ob[1], ny0))
        ch.append(ix * iy / (ob[2] * ob[3] + (nx1 - nx0) * (ny1 - ny0) - ix * iy + 1e-9))
        a["bbox"] = [float(nx0), float(ny0), float(nx1 - nx0), float(ny1 - ny0)]
        a["area"] = float((nx1 - nx0) * (ny1 - ny0))
        n += 1
    f = f"data/apt36k_e2e/{TAG}/annotations/e2e_test_{suf}_{m}.json"
    json.dump(out, open(f, "w"))
    print(
        f'{m}: {n} of {len(out["annotations"])} boxes refined; median IoU old/new {np.median(ch):.2f}; share with IoU < 0.7: {100 * np.mean(np.array(ch) < 0.7):.0f}% -> {f}',
        flush=True,
    )
