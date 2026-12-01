"""Supplementary figure: random examples (not selected by outcome). 12 animals drawn at random (numpy default_rng(0)) from the
APT-36K test animals with overlap (maxiou) > 0.3 and at least 8 annotated keypoints, at most one per clip. Plain RTMPose-s (seed 0, top) and
neighbour-box model (seed 0, detected neighbour boxes, bottom), annotated target boxes. Raw model outputs.
Run from C:\\poseproj\\mmpose: python ../tools/figS1_random_gallery.py Output: ../records/figS_random_gallery.png (+ .json)
"""

import json, numpy as np, matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

exec(open("../tools/error_breakdown.py").read().split("RS = (0.05, 0.1, 0.2)")[0])
MI = np.array([a["maxiou"] for a in anns])
IMG = {i["id"]: i for i in gt["images"]}
SK = [
    (0, 1),
    (0, 2),
    (1, 2),
    (2, 3),
    (3, 4),
    (3, 5),
    (5, 6),
    (6, 7),
    (3, 8),
    (8, 9),
    (9, 10),
    (4, 11),
    (11, 12),
    (12, 13),
    (4, 14),
    (14, 15),
    (15, 16),
]


def flags(K):
    P = K[:, :, :2]
    dA = np.linalg.norm(P - G[:, :, :2], axis=2) / L[:, None]
    dN = np.linalg.norm(P - GN[:, :, :2], axis=2) / LN[:, None]
    sep = np.linalg.norm(G[:, :, :2] - GN[:, :, :2], axis=2) / L[:, None]
    wrong = VIS & (dA >= 0.1)
    swap = wrong & (GN[:, :, 2] > 0) & (sep >= 0.2) & HASN[:, None] & (dN < 0.1)
    return wrong, swap


Ka = K_crop("work_dirs/APT36K_mask/ctrl/E04s_rtmpose-s/preds.keypoints.json")
Kb = K_crop("work_dirs/APT36K_mask/nbch_d1/R04snbE/preds.keypoints.json")
wa, sa = flags(Ka)
wb, sb = flags(Kb)
pool = np.where((MI > 0.3) & (VIS.sum(1) >= 8))[0]
pool = pool[np.random.default_rng(0).permutation(len(pool))]
pick, seen = [], set()
for i in pool:
    if vid[i] not in seen:
        pick.append(i)
        seen.add(vid[i])
    if len(pick) == 12:
        break
OKC, SWC, WRC = "#1baf7a", "#d03b3b", "#eda100"
NC = 6
fig, ax = plt.subplots(4, NC, figsize=(3.0 * NC, 13.0), dpi=170)
for c, i in enumerate(pick):
    im = Image.open("data/apt36k_overlap/images/" + IMG[anns[i]["image_id"]]["file_name"]).convert("RGB")
    j = NB[i]
    b1, b2 = BX[i], BX[j]
    x0, y0 = min(b1[0], b2[0]), min(b1[1], b2[1])
    x1, y1 = max(b1[0] + b1[2], b2[0] + b2[2]), max(b1[1] + b1[3], b2[1] + b2[3])
    m = 0.08 * max(x1 - x0, y1 - y0)
    x0, y0, x1, y1 = max(0, x0 - m), max(0, y0 - m), min(im.width, x1 + m), min(im.height, y1 + m)
    for r, (K, w, s, name) in enumerate(((Ka, wa, sa, "Plain model"), (Kb, wb, sb, "With box-cue channel"))):
        a = ax[2 * (c // NC) + r, c % NC]
        a.imshow(im)
        a.set_xlim(x0, x1)
        a.set_ylim(y1, y0)
        a.axis("off")
        a.add_patch(plt.Rectangle(b1[:2], b1[2], b1[3], fill=False, ec="white", lw=1.6))
        a.add_patch(plt.Rectangle(b2[:2], b2[2], b2[3], fill=False, ec="white", lw=1.2, ls=(0, (4, 3))))
        for u, v in SK:
            if VIS[i, u] and VIS[i, v]:
                a.plot(K[i, [u, v], 0], K[i, [u, v], 1], color="white", lw=0.9, alpha=0.9, zorder=2)
        for k in range(17):
            if not VIS[i, k]:
                continue
            col, mk, sz = (SWC, "X", 70) if s[i, k] else (WRC, "^", 48) if w[i, k] else (OKC, "o", 34)
            a.scatter(
                K[i, k, 0], K[i, k, 1], s=sz, c=col, marker=mk, edgecolors="white", linewidths=0.8, zorder=3
            )
        a.set_title(
            f"{'Plain' if r == 0 else 'Neighbour-box'}, {SP[i]}, overlap {MI[i]:.2f}\n{int(s[i].sum())} on neighbour, {int((w[i] & ~s[i]).sum())} other errors, of {int(VIS[i].sum())}",
            fontsize=7.5,
        )
h = [
    plt.Line2D(
        [], [], marker="o", ls="", mfc=OKC, mec="white", ms=7, label="correct (within 0.1 of box side)"
    ),
    plt.Line2D([], [], marker="X", ls="", mfc=SWC, mec="white", ms=9, label="on the neighbouring animal"),
    plt.Line2D([], [], marker="^", ls="", mfc=WRC, mec="white", ms=8, label="other error"),
    plt.Line2D([], [], color="0.4", lw=1.6, label="target box"),
    plt.Line2D([], [], color="0.4", lw=1.2, ls=(0, (4, 3)), label="neighbour box"),
]
fig.legend(handles=h, loc="lower center", ncol=5, fontsize=8.5, frameon=False)
fig.subplots_adjust(left=0.01, right=0.99, top=0.97, bottom=0.04, wspace=0.03, hspace=0.18)
fig.savefig("../records/figS_random_gallery.png", facecolor="white")
json.dump(
    [
        dict(
            ann_id=anns[i]["id"],
            species=str(SP[i]),
            file=IMG[anns[i]["image_id"]]["file_name"],
            maxiou=float(MI[i]),
            plain_swaps=int(sa[i].sum()),
            proposed_swaps=int(sb[i].sum()),
        )
        for i in pick
    ],
    open("../records/figS_random_gallery.json", "w"),
    indent=1,
)
print(len(pool), "in pool;", open("../records/figS_random_gallery.json").read())
