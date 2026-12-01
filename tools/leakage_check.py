"""train/test near-duplicate audit.
Difference hash (16x16 = 256 bits) of every AP-10K split-1 train image and every test frame; reports the closest train image for each test frame.
CPU, cached, budget s per call. Run from C:\\poseproj\\mmpose: python ../tools/leakage_check.py -> ../records/leakage_check.md
"""

import json, os, sys, time, pickle, numpy as np
from PIL import Image

T0 = time.time()
BUD = float(os.environ.get("BUDGET", "140"))
CF = "../records/cache_hash_1123.pkl"
H = pickle.load(open(CF, "rb")) if os.path.exists(CF) else {}


def dh(p):
    im = Image.open(p)
    im.draft("L", (128, 128))
    a = np.asarray(im.convert("L").resize((17, 16), Image.BILINEAR), dtype=np.int16)
    return np.packbits((a[:, 1:] > a[:, :-1]).ravel())


SETS = {
    "train": (
        "data/ap10k/data/",
        [i["file_name"] for i in json.load(open("data/ap10k/annotations/ap10k-train-split1.json"))["images"]],
    ),
    "apt36k": (
        "data/apt36k_overlap/images/",
        [
            i["file_name"]
            for i in json.load(open("data/apt36k_overlap/annotations/apt36k_overlap_test.json"))["images"]
        ],
    ),
    "aptv2": (
        "data/aptv2_overlap/images/",
        [
            i["file_name"]
            for i in json.load(open("data/aptv2_overlap/annotations/aptv2_overlap_test_newclips.json"))[
                "images"
            ]
        ],
    ),
}
n = 0
for s, (root, fs) in SETS.items():
    for f in fs:
        k = s + "/" + f
        if k in H:
            continue
        if time.time() - T0 > BUD:
            pickle.dump(H, open(CF, "wb"))
            print("OUT OF TIME - run again; hashed", len(H))
            sys.exit(0)
        try:
            H[k] = dh(root + f)
        except Exception as e:
            H[k] = None
            print("unreadable", k, repr(e)[:80])
        n += 1
pickle.dump(H, open(CF, "wb"))
tr = [(f, H["train/" + f]) for f in SETS["train"][1] if H["train/" + f] is not None]
TR = np.stack([h for _, h in tr])
POP = np.array([bin(i).count("1") for i in range(256)], np.uint8)
out = [
    "# Near-duplicate audit: AP-10K split-1 training images vs test frames (256-bit difference hash; 0 = identical, about 128 = unrelated)\n",
    f"training images hashed: {len(tr)}\n",
    "| test set | frames | min distance | frames with a training image at distance <= 10 | <= 20 | <= 40 | median of the closest distances |",
    "|---|---|---|---|---|---|---|",
]
ex = []
for s in ("apt36k", "aptv2"):
    fs = [f for f in SETS[s][1] if H[s + "/" + f] is not None]
    best = []
    for f in fs:
        d = POP[np.bitwise_xor(TR, H[s + "/" + f][None])].sum(1)
        j = int(d.argmin())
        best.append((int(d[j]), f, tr[j][0]))
    b = np.array([x[0] for x in best])
    out.append(
        f"| {s} | {len(fs)} | {b.min()} | {(b <= 10).sum()} | {(b <= 20).sum()} | {(b <= 40).sum()} | {np.median(b):.0f} |"
    )
    ex += [(s,) + x for x in sorted(best)[:6]]
out += [
    "\n## Closest pairs (to inspect by eye)\n",
    "| test set | distance | test frame | closest training image |",
    "|---|---|---|---|",
] + [f"| {s} | {d} | {a} | {b} |" for s, d, a, b in ex]
t = "\n".join(out) + "\nDONE\n"
open("../records/leakage_check.md", "w").write(t)
print(t)
