"""error rates of RTMO-s (O01A) on the AP-10K validation split, to set the simulated proposal errors of the BUCTD-style model B02
(BUCTD derives its sampling from the bottom-up model's error statistics). No test data. CPU, seconds.
An annotated animal is matched to the RTMO detection with the highest box IoU (>= 0.5). For each annotated keypoint of a matched animal, in this order:
missed (score < 0.3) | swap (>= 0.1 L from its annotation and < 0.1 L_nb from the same keypoint of the most-overlapping neighbour) |
inversion (>= 0.1 L and < 0.1 L from its left/right counterpart) | far (>= 0.1 L) | near (< 0.1 L). L = longer box side.
Run from C:\\poseproj\\mmpose: python ../tools/pose_proposal_calibrate.py Output: ../records/buctd_calibration_1124.md
"""

import json, numpy as np
from collections import defaultdict

G = json.load(open("data/ap10k/annotations/ap10k-val-split1.json"))
P = defaultdict(list)
for p in json.load(open("work_dirs/E2E_APT/RTMO_AP10K/O01A_val/preds.keypoints.json")):
    P[p["image_id"]].append(p)
FLIP = [1, 0, 2, 3, 4, 8, 9, 10, 5, 6, 7, 14, 15, 16, 11, 12, 13]
by = defaultdict(list)
for a in G["annotations"]:
    by[a["image_id"]].append(a)


def iou(a, b):
    ix = max(0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    i = ix * iy
    return i / (a[2] * a[3] + b[2] * b[3] - i + 1e-9)


n_an = n_match = 0
C = defaultdict(int)
Cn = defaultdict(int)
near = []
far = []
for a in G["annotations"]:
    if a["num_keypoints"] == 0:
        continue
    n_an += 1
    best, bi = None, 0.5
    for p in P.get(a["image_id"], []):
        v = iou(a["bbox"], p["bbox"])
        if v >= bi:
            best, bi = p, v
    if best is None:
        continue
    n_match += 1
    K = np.array(a["keypoints"], float).reshape(-1, 3)
    Q = np.array(best["keypoints"], float).reshape(-1, 3)
    L = max(a["bbox"][2], a["bbox"][3])
    nb, ni = None, 0.0
    for o in by[a["image_id"]]:
        if o["id"] != a["id"]:
            v = iou(a["bbox"], o["bbox"])
            if v > ni:
                nb, ni = o, v
    NK = np.array(nb["keypoints"], float).reshape(-1, 3) if nb else None
    LN = max(nb["bbox"][2], nb["bbox"][3]) if nb else 1
    for k in range(17):
        if K[k, 2] <= 0:
            continue
        has_nb = NK is not None and NK[k, 2] > 0
        D = Cn if has_nb else C
        d = np.linalg.norm(Q[k, :2] - K[k, :2]) / L
        if Q[k, 2] < 0.3:
            D["miss"] += 1
        elif d >= 0.1 and has_nb and np.linalg.norm(Q[k, :2] - NK[k, :2]) / LN < 0.1:
            D["swap"] += 1
        elif (
            d >= 0.1
            and FLIP[k] != k
            and K[FLIP[k], 2] > 0
            and np.linalg.norm(Q[k, :2] - K[FLIP[k], :2]) / L < 0.1
        ):
            D["inv"] += 1
        elif d >= 0.1:
            D["far"] += 1
            far.append((Q[k, :2] - K[k, :2]) / L)
        else:
            D["near"] += 1
            near.append((Q[k, :2] - K[k, :2]) / L)
T = {k: C[k] + Cn[k] for k in ("miss", "swap", "inv", "far", "near")}
N = sum(T.values())
Nn = sum(Cn.values())
near = np.array(near)
far = np.array(far)
r = dict(
    p_empty=round(1 - n_match / n_an, 3),
    p_miss=round(T["miss"] / N, 3),
    p_swap=round(Cn["swap"] / max(Nn, 1), 3),
    p_inv=round(T["inv"] / N, 3),
    p_far=round(T["far"] / N, 3),
    jit=round(float(near.std()), 3),
    jit_far=round(float(far.std()), 3),
)
out = [
    "# RTMO-s (O01A) error rates on the AP-10K validation split (for the BUCTD-style model B02)\n",
    f"- annotated animals with keypoints: {n_an}; matched to an RTMO detection (IoU >= 0.5): {n_match} ({100 * n_match / n_an:.1f}%)",
    f"- annotated keypoints of matched animals: {N}; of these on animals whose most-overlapping neighbour has the same keypoint annotated: {Nn}",
    "- shares of all keypoints: " + ", ".join(f"{k} {100 * T[k] / N:.1f}%" for k in T),
    "- shares where a neighbour keypoint exists: "
    + ", ".join(f"{k} {100 * Cn[k] / max(Nn, 1):.1f}%" for k in T),
    f"- displacement per axis, in units of the box side: near sd {near.std():.3f}; far sd {far.std():.3f}",
    f"- parameters for PoseProposalChannel: {json.dumps(r)}",
    '- B01 used: {"p_empty": 0.15, "p_miss": 0.1, "p_swap": 0.1, "p_inv": 0.05, "p_far": 0.1, "jit": 0.03, "jit_far": 0.2}',
]
t = "\n".join(out) + "\n"
open("../records/buctd_calibration_1124.md", "w").write(t)
print(t)
