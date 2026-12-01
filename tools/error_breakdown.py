"""closing list item 2. Keypoint error breakdown after Ronchi & Perona (ICCV 2017) on the APT-36K overlap test, plus
'Ori-Swap' (their swap logic with a PCK-style radius), next to our own swap rate. True target box (crop predictions) and end-to-end (D2 detections, RTMO).
Definitions (ks = exp(-d^2 / (2 * area * (2 sigma)^2)), AP-10K sigmas, area of the instance the keypoint is compared with):
  Good ks > .85 | Jitter .5 <= ks <= .85 | Inversion ks < .5 and ks >= .5 with the left/right counterpart of the same animal |
  Swap ks < .5 and ks >= .5 with the same keypoint or its left/right counterpart of ANY other annotated animal in the frame | Miss otherwise.
  A keypoint that meets both Inversion and Swap is counted as Inversion (the paper gives no rule); its share is reported ('both').
  Ori-Swap-R(r): distance to own keypoint >= r * L (L = longer box side of the target) and < r * L_q to the same keypoint of any other animal q.
Rates are shares of valid keypoints (annotated and predicted) of the animals in the group; a model = mean over its seeds.
CPU. Run from C:\\poseproj\\mmpose: python ../tools/error_breakdown.py Output: ../records/error_breakdown.md
"""

import json, os, sys
from collections import defaultdict
import numpy as np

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
B = int(os.environ.get("B", "2000"))
FLIP = np.array([1, 0, 2, 3, 4, 8, 9, 10, 5, 6, 7, 14, 15, 16, 11, 12, 13])
HASF = FLIP != np.arange(17)
gt = json.load(open("data/apt36k_overlap/annotations/apt36k_overlap_test.json"))
anns = gt["annotations"]
N = len(anns)
idx = {a["id"]: i for i, a in enumerate(anns)}
CAT = {c["id"]: c["name"] for c in gt["categories"]}
SP = np.array([CAT[a["category_id"]] for a in anns])
GEO = {i["id"]: i for i in json.load(open("data/apt36k_mask/annotations/apt36k_mask_test.json"))["images"]}
vid = np.array([a["video_id"] for a in anns])
G = np.array([a["keypoints"] for a in anns], float).reshape(N, 17, 3)
VIS = G[:, :, 2] > 0
BX = np.array([a["bbox"] for a in anns], float)
L = BX[:, 2:].max(1)
AREA = np.array([max(a["area"], 1.0) for a in anns])
by = defaultdict(list)
for i, a in enumerate(anns):
    by[a["image_id"]].append(i)


def iou(a, b):
    ix = max(0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    i = ix * iy
    return i / (a[2] * a[3] + b[2] * b[3] - i + 1e-9)


NB = np.full(N, -1)
PIOU = np.zeros(N)
for idxs in by.values():
    for i in idxs:
        for j in idxs:
            if j != i:
                v = iou(BX[i], BX[j])
                if v > PIOU[i] or NB[i] < 0:
                    PIOU[i], NB[i] = max(v, PIOU[i]), j
HASN = NB >= 0
NBs = np.where(HASN, NB, 0)
GN = G[NBs]
LN = L[NBs]


def K_crop(f):
    K = np.full((N, 17, 3), np.nan)
    for p in json.load(open(f)):
        if p["image_id"] in idx and p["image_id"] in GEO:
            g = GEO[p["image_id"]]
            k = np.array(p["keypoints"], float).reshape(-1, 3)
            k[:, 0] = k[:, 0] / g["s"] + g["x0"]
            k[:, 1] = k[:, 1] / g["s"] + g["y0"]
            K[idx[p["image_id"]]] = k
    return K


_E = {}


def K_e2e(f, ej="data/apt36k_e2e/D2/annotations/e2e_test.json"):
    if ej not in _E:
        _E[ej] = {i["id"]: i for i in json.load(open(ej))["images"]}
    I = _E[ej]
    byf = defaultdict(list)
    for p in json.load(open(f)):
        i = I[p["image_id"]]
        k = np.array(p["keypoints"], float).reshape(-1, 3)
        k[:, 0] = k[:, 0] / i["s"] + i["x0"]
        k[:, 1] = k[:, 1] / i["s"] + i["y0"]
        byf[i["orig_image_id"]].append((i["det_bbox"], k))
    return match(byf)


def K_rtmo(f):
    byf = defaultdict(list)
    for p in json.load(open(f)):
        byf[p["image_id"]].append((p["bbox"], np.array(p["keypoints"], float).reshape(-1, 3)))
    return match(byf)


def match(byf):
    K = np.full((N, 17, 3), np.nan)
    for i in range(N):
        best, bi = None, 0.5
        for b, k in byf.get(anns[i]["image_id"], []):
            v = iou(BX[i], b)
            if v >= bi:
                best, bi = k, v
        if best is not None:
            K[i] = best
    return K


RS = (0.05, 0.1, 0.2)


def stats(K):
    ok = ~np.isnan(K[:, 0, 0])
    P = np.nan_to_num(K[:, :, :2])
    val = VIS & ok[:, None]
    d2 = ((P - G[:, :, :2]) ** 2).sum(2)
    ks = np.exp(-d2 / (2 * AREA[:, None] * (2 * SIG[None]) ** 2))
    dA = np.sqrt(d2) / L[:, None]
    dN = np.linalg.norm(P - GN[:, :, :2], axis=2) / LN[:, None]
    sep = np.linalg.norm(G[:, :, :2] - GN[:, :, :2], axis=2) / L[:, None]
    wrong = val & (dA >= 0.1)
    elig = val & (GN[:, :, 2] > 0) & (sep >= 0.2) & HASN[:, None]
    oswap = elig & wrong & (dN < 0.1)
    Gf = G[:, FLIP]
    ksf = np.exp(-((P - Gf[:, :, :2]) ** 2).sum(2) / (2 * AREA[:, None] * (2 * SIG[FLIP][None]) ** 2))
    inv_c = HASF[None] & (Gf[:, :, 2] > 0) & (ksf >= 0.5)
    sw_c = np.zeros((N, 17), bool)
    near = {r: np.zeros((N, 17), bool) for r in RS}
    for idxs in by.values():
        if len(idxs) < 2:
            continue
        ii = np.array(idxs)
        for a in ii:
            q = ii[ii != a]
            Gq = G[q]
            dq2 = ((P[a][None] - Gq[:, :, :2]) ** 2).sum(2)
            vq = Gq[:, :, 2] > 0
            k1 = np.exp(-dq2 / (2 * AREA[q][:, None] * (2 * SIG[None]) ** 2)) * vq
            Gqf = Gq[:, FLIP]
            k2 = (
                np.exp(
                    -((P[a][None] - Gqf[:, :, :2]) ** 2).sum(2)
                    / (2 * AREA[q][:, None] * (2 * SIG[FLIP][None]) ** 2)
                )
                * (Gqf[:, :, 2] > 0)
                * HASF[None]
            )
            sw_c[a] = (np.maximum(k1, k2) >= 0.5).any(0)
            dq = np.sqrt(dq2) / L[q][:, None]
            for r in RS:
                near[r][a] = ((dq < r) & vq).any(0)
    low = val & (ks < 0.5)
    good = val & (ks > 0.85)
    jit = val & ~good & ~low
    inv = low & inv_c
    swp = low & ~inv_c & sw_c
    both = low & inv_c & sw_c
    miss = low & ~inv_c & ~sw_c
    f = lambda z: z.sum(1).astype(float)
    d = dict(
        ok=ok.astype(float),
        val=f(val),
        cor=f(val & ~wrong),
        elig=f(elig),
        oswap=f(oswap),
        good=f(good),
        jit=f(jit),
        inv=f(inv),
        swp=f(swp),
        both=f(both),
        miss=f(miss),
    )
    for r in RS:
        d[f"ori{r}"] = f(val & (dA >= r) & near[r])
    return d


def seeds(root, m, s0=None):
    return [
        f
        for f in [f"{root}/{s0 or m}/preds.keypoints.json"]
        + [f"{root}/{m}_seed{s}/preds.keypoints.json" for s in (1, 2)]
        if os.path.exists(f)
    ]


MS = "work_dirs/APT36K_mask"
E2 = "work_dirs/E2E_APT/D2"
RUNS = [
    ("TB", "plain", K_crop, seeds(f"{MS}/ctrl", "E04s_rtmpose-s")),
    ("TB", "empty channel", K_crop, seeds(f"{MS}/ctrl", "R04snb0")),
    ("TB", "neighbour ch., annotated neighbours", K_crop, seeds(f"{MS}/nbch_gt", "R04snb")),
    ("TB", "neighbour ch., D1 neighbours", K_crop, seeds(f"{MS}/nbch_d1", "R04snb")),
    ("TB", "safe ch. (proposed), annotated neighbours", K_crop, seeds(f"{MS}/nbch_gt", "R04snbE")),
    ("TB", "safe ch. (proposed), D1 neighbours", K_crop, seeds(f"{MS}/nbch_d1", "R04snbE")),
    ("TB", "safe ch. (proposed), no boxes", K_crop, seeds(f"{MS}/nbch_none", "R04snbE")),
    ("TB", "neighbour ch. (not safe), no boxes", K_crop, seeds(f"{MS}/nbch_none", "R04snb")),
    ("TB", "own-box ch.", K_crop, seeds(f"{MS}/ownch", "R04sown", "R04sown_s0r")),
    ("E2E", "plain", K_e2e, seeds(f"{E2}/ctrl", "E04s_rtmpose-s")),
    ("E2E", "neighbour ch.", K_e2e, seeds(f"{E2}/nbch", "R04snb")),
    ("E2E", "safe ch. (proposed)", K_e2e, seeds(f"{E2}/nbch", "R04snbE")),
    ("E2E", "own-box ch.", K_e2e, seeds(f"{E2}/ownch", "R04sown", "R04sown_s0r")),
    (
        "E2E",
        "RTMO-s, 3 recipes as seeds",
        K_rtmo,
        [f"work_dirs/E2E_APT/RTMO/{k}/preds.keypoints.json" for k in ("O01r", "O01A", "O01B")],
    ),
]
import pickle, time

CACHE = "../records/cache_err_1122"
os.makedirs(CACHE, exist_ok=True)
T0 = time.time()
BUD = float(os.environ.get("BUDGET", "140"))
R = {}
for tag, name, fn, fs in RUNS:
    per = []
    for f in fs:
        cf = f"{CACHE}/" + f.replace("/", "_") + ".pkl"
        if os.path.exists(cf):
            per.append(pickle.load(open(cf, "rb")))
            continue
        if time.time() - T0 > BUD:
            print("OUT OF TIME - run again")
            sys.exit(0)
        s = stats(fn(f))
        pickle.dump(s, open(cf, "wb"))
        per.append(s)
    R[(tag, name)] = ({k: np.mean([p[k] for p in per], 0) for k in per[0]}, len(per))
uv = np.unique(vid)
vi = np.searchsorted(uv, vid)
W = np.random.default_rng(0).multinomial(len(uv), np.ones(len(uv)) / len(uv), size=B).astype(float)


def rb(a, b, key, den, m):
    f = lambda z: W @ np.bincount(vi[m], weights=z[m], minlength=len(uv))
    d = 100 * (f(a[key]) / np.maximum(f(a[den]), 1e-9) - f(b[key]) / np.maximum(f(b[den]), 1e-9))
    return f"{100 * (a[key][m].sum() / max(a[den][m].sum(), 1e-9) - b[key][m].sum() / max(b[den][m].sum(), 1e-9)):+.2f} [{np.percentile(d, 2.5):+.2f}, {np.percentile(d, 97.5):+.2f}]"


GR = (
    ("has neighbour", HASN),
    ("IoU<=0.1", HASN & (PIOU <= 0.1)),
    ("IoU>0.3", PIOU > 0.3),
    ("IoU>0.5", PIOU > 0.5),
)
pc = lambda s, k, den, m: 100 * s[k][m].sum() / max(s[den][m].sum(), 1e-9)
out = [
    "# Keypoint error breakdown (Ronchi & Perona) and Ori-Swap, APT-36K overlap test (22 Nov 2026)\n",
    "TB = annotated target box; E2E = D2 detections or RTMO, each annotated animal takes the prediction with the highest box IoU (>= 0.5). Shares of valid keypoints, %.\n",
    "| setting | model | seeds | group | animals found | found % | PCK | Good | Jitter | Inversion | Swap | Miss | both inv+swap | our swap (of eligible) | Ori-Swap-R 0.05 | 0.1 | 0.2 |",
    "|" + "---|" * 17,
]
for (tag, name), (s, n) in R.items():
    for g, gm in GR:
        m = gm & (s["ok"] > 0)
        out.append(
            f"| {tag} | {name} | {n} | {g} | {int(m.sum())} | {100 * s['ok'][gm].mean():.1f} | {pc(s, 'cor', 'val', m):.1f} | "
            + " | ".join(f"{pc(s, k, 'val', m):.1f}" for k in ("good", "jit", "inv", "swp", "miss", "both"))
            + f" | {pc(s, 'oswap', 'elig', m):.1f} | "
            + " | ".join(f"{pc(s, f'ori{r}', 'val', m):.1f}" for r in RS)
            + " |"
        )
out += [
    "\n## Differences against the plain model (paired bootstrap over videos, animals found by both)\n",
    "| setting | model | group | d PCK | d Swap (R&P) | d Miss | d Jitter | d Inversion | d our swap | d Ori-Swap-R 0.1 |",
    "|" + "---|" * 10,
]
for (tag, name), (s, n) in R.items():
    if name == "plain":
        continue
    b = R[(tag, "plain")][0]
    for g, gm in GR[2:]:
        m = gm & (s["ok"] > 0) & (b["ok"] > 0)
        out.append(
            f"| {tag} | {name} | {g} | "
            + " | ".join(
                rb(s, b, k, d, m)
                for k, d in (
                    ("cor", "val"),
                    ("swp", "val"),
                    ("miss", "val"),
                    ("jit", "val"),
                    ("inv", "val"),
                    ("oswap", "elig"),
                    ("ori0.1", "val"),
                )
            )
            + " |"
        )
out += [
    "\n## By species, annotated target box, animals with IoU > 0.3 (species with at least 30 such animals)\n",
    "| species | animals | PCK plain | PCK proposed (D1 neighbours) | PCK own-box | Swap (R&P) plain | proposed | own-box | our swap plain | proposed | own-box |",
    "|" + "---|" * 11,
]
a, p_, o = (
    R[("TB", "plain")][0],
    R[("TB", "safe ch. (proposed), D1 neighbours")][0],
    R[("TB", "own-box ch.")][0],
)
for sp in sorted(set(SP), key=lambda z: -((SP == z) & (PIOU > 0.3)).sum()):
    m = (SP == sp) & (PIOU > 0.3)
    if m.sum() >= 30:
        out.append(
            f"| {sp} | {int(m.sum())} | "
            + " | ".join(
                f"{pc(x, k, d, m):.1f}"
                for k, d in (("cor", "val"), ("swp", "val"), ("oswap", "elig"))
                for x in (a, p_, o)
            )
            + " |"
        )
txt = "\n".join(out) + "\n"
open("../records/error_breakdown.md", "w").write(txt)
print(txt)
