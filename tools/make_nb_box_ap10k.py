"""AP-10K test: neighbour-box file from detected boxes (with the annotated boxes of the other animals,
the box channel would use ground-truth information at test time). json {image_id: [[x, y, w, h], ...]} in image coordinates, score >= 0.2,
top 20; the target's own detection is removed inside NeighbourBoxChannel (IoU >= 0.7 with the target box).
Run from C:\\poseproj\\mmpose (any env): python ../tools/make_nb_box_ap10k.py Input: work_dirs/E2E_APT/dets/AP10K_TEST_D1.json
"""

import json
from collections import defaultdict

D = defaultdict(list)
for x in json.load(open("work_dirs/E2E_APT/dets/AP10K_TEST_D1.json")):
    if x["score"] >= 0.2 and x["bbox"][2] > 4 and x["bbox"][3] > 4:
        D[x["image_id"]].append(x)
out = {str(k): [x["bbox"] for x in sorted(v, key=lambda x: -x["score"])[:20]] for k, v in D.items()}
json.dump(out, open("data/ap10k/annotations/nb_boxes_test_d1.json", "w"))
print(len(out), "images,", sum(map(len, out.values())), "boxes")
