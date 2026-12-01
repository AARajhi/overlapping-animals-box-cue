"""Scores the real-overlap end-to-end test: target boxes detected by YOLO (D0 plain / D1 occlusion-aware), crops plain ('ctrl')
or with neighbour-box dimming from the other detections ('dim'). Predictions are mapped back to the frame.
(a) frame-level keypoint AP, class-agnostic, AP-10K sigmas, against all labelled APT-36K animals of the 3,345 overlap frames; also with only the
    animals of overlap > 0.3 counted (the others ignored). Prediction score = detection score x mean keypoint score.
(b) per animal: each labelled animal takes the detection with the highest box IoU (>= 0.5); found rate, PCK@0.1, swap rate, confident-wrong;
    dim - ctrl with paired bootstrap over videos (same detections in both).
CPU. Run from C:\\poseproj\\mmpose: python ../tools/e2e_apt36k_eval.py Output: ../records/e2e_apt36k_eval.md
"""

import contextlib, io, json, os
from collections import defaultdict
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
B = int(os.environ.get("B", "2000"))
GT = json.load(open("data/apt36k_overlap/annotations/apt36k_overlap_test.json"))
anns = GT["annotations"]
N = len(anns)
vid = np.array([a["video_id"] for a in anns])
G = np.array([a["keypoints"] for a in anns], float).reshape(N, 17, 3)
VIS = G[:, :, 2] > 0
BX = np.array([a["bbox"] for a in anns], float)
L = BX[:, 2:].max(1)
MI = np.array([a["maxiou"] for a in anns])
by = defaultdict(list)
for i, a in enumerate(anns):
    by[a["image_id"]].append(i)


def iou(a, b):
    ix = max(0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    i = ix * iy
    return i / (a[2] * a[3] + b[2] * b[3] - i + 1e-9)


NB = np.full(N, -1)
PI = np.zeros(N)
for idxs in by.values():
    for i in idxs:
        for j in idxs:
            if j != i:
                v = iou(BX[i], BX[j])
                if v > PI[i] or NB[i] < 0:
                    PI[i], NB[i] = max(v, PI[i]), j
HASN = NB >= 0
NBs = np.where(HASN, NB, 0)
GN = G[NBs]
LN = L[NBs]


def coco(subset):
    g = json.loads(json.dumps(GT))
    for a in g["annotations"]:
        a["category_id"] = 1
        a["iscrowd"] = 0 if subset is None or a["maxiou"] > subset else 1
    g["categories"] = [{"id": 1, "name": "animal"}]
    with contextlib.redirect_stdout(io.StringIO()):
        c = COCO()
        c.dataset = g
        c.createIndex()
    return c


CG = {None: coco(None), 0.3: coco(0.3)}
import time, pickle

T0 = time.time()
BUDGET = float(os.environ.get("BUDGET", "1e9"))
CACHE = "../records/cache_e2e_apt"
os.makedirs(CACHE, exist_ok=True)


class OutOfTime(Exception):
    pass


def run(tag, ver, m):
    cf = f"{CACHE}/{tag}_{ver}_{m}.pkl"
    if os.path.exists(cf):
        return pickle.load(open(cf, "rb"))
    if time.time() - T0 > BUDGET:
        raise OutOfTime()
    r = run_(tag, ver, m)
    if r is not None:
        pickle.dump(r, open(cf, "wb"))
    return r


def run_(tag, ver, m):
    E = json.load(open(f"data/apt36k_e2e/{tag}/annotations/e2e_test.json"))
    I = {i["id"]: i for i in E["images"]}
    pf = f"work_dirs/E2E_APT/{tag}/{ver}/{m}/preds.keypoints.json"
    if not os.path.exists(pf):
        return None
    P = []
    byf = defaultdict(list)
    for p in json.load(open(pf)):
        i = I[p["image_id"]]
        k = np.array(p["keypoints"], float).reshape(-1, 3)
        k[:, 0] = k[:, 0] / i["s"] + i["x0"]
        k[:, 1] = k[:, 1] / i["s"] + i["y0"]
        P.append(
            dict(
                image_id=i["orig_image_id"],
                category_id=1,
                keypoints=[float(v) for v in k.ravel()],
                score=float(i["det_score"] * k[:, 2].mean()),
            )
        )
        byf[i["orig_image_id"]].append((i["det_bbox"], k))
    res = {}
    for sub, c in CG.items():
        with contextlib.redirect_stdout(io.StringIO()):
            ev = COCOeval(c, c.loadRes(P), "keypoints")
            ev.params.kpt_oks_sigmas = SIG
            ev.evaluate()
            ev.accumulate()
            ev.summarize()
        res[sub] = 100 * ev.stats[0]
    K = np.full((N, 17, 3), np.nan)
    for i in range(N):
        best, bi = None, 0.5
        for b, k in byf.get(anns[i]["image_id"], []):
            v = iou(BX[i], b)
            if v >= bi:
                best, bi = k, v
        if best is not None:
            K[i] = best
    return res, K


def stats(K):
    ok = ~np.isnan(K[:, 0, 0])
    P = np.nan_to_num(K[:, :, :2])
    sc = np.nan_to_num(K[:, :, 2])
    dA = np.linalg.norm(P - G[:, :, :2], axis=2) / L[:, None]
    dN = np.linalg.norm(P - GN[:, :, :2], axis=2) / LN[:, None]
    sep = np.linalg.norm(G[:, :, :2] - GN[:, :, :2], axis=2) / L[:, None]
    val = VIS & ok[:, None]
    wrong = val & (dA >= 0.1)
    elig = val & (GN[:, :, 2] > 0) & (sep >= 0.2) & HASN[:, None]
    swap = elig & wrong & (dN < 0.1)
    f = lambda z: z.sum(1).astype(float)
    return dict(
        ok=ok.astype(float),
        val=f(val),
        cor=f(val & ~wrong),
        elig=f(elig),
        swap=f(swap),
        cw=f(wrong & (sc >= 0.3)),
    )


uv = np.unique(vid)
vi = np.searchsorted(uv, vid)
W = np.random.default_rng(0).multinomial(len(uv), np.ones(len(uv)) / len(uv), size=B).astype(float)


def rb(na, da, nb, db, m):
    f = lambda z: W @ np.bincount(vi[m], weights=z[m], minlength=len(uv))
    d = 100 * (f(na) / np.maximum(f(da), 1e-9) - f(nb) / np.maximum(f(db), 1e-9))
    return f"{100 * (na[m].sum() / max(da[m].sum(), 1e-9) - nb[m].sum() / max(db[m].sum(), 1e-9)):+.2f} [{np.percentile(d, 2.5):+.2f}, {np.percentile(d, 97.5):+.2f}]"


out = [
    "# Real overlap, END-TO-END with detected target boxes (APT-36K, 3,345 frames, 7,951 labelled animals)\n",
    "## (a) Frame-level keypoint AP (class-agnostic); E08 / E11b = mean of 3 seeds\n",
    "| detector | model | AP all, plain | AP all, dimmed | AP overlap > 0.3, plain | AP overlap > 0.3, dimmed |",
    "|---|---|---|---|---|---|",
]
OUT2 = [
    "\n## (b) Per labelled animal (detection with box IoU >= 0.5); dimmed - plain, paired bootstrap over videos\n",
    "| detector | model | group | animals found % | PCK plain | PCK dimmed | d PCK [95% CI] | swap % plain | swap % dimmed | d swap [95% CI] | d confident-wrong [95% CI] |",
    "|---|---|---|---|---|---|---|---|---|---|---|",
]
try:
    for tag in os.environ.get("TAGS", "D0,D1").split(","):
        for m, seeds in (
            ("E08", ("", "_seed1", "_seed2")),
            ("E11b", ("", "_seed1", "_seed2")),
            ("E06_teacher", ("",)),
        ):
            R = {v: [run(tag, v, m + s) for s in seeds] for v in ("ctrl", "dim")}
            R = {v: [r for r in R[v] if r] for v in R}
            if not R["ctrl"] or not R["dim"]:
                continue
            a_ = {v: {sub: np.mean([r[0][sub] for r in R[v]]) for sub in (None, 0.3)} for v in R}
            out.append(
                f"| {tag} | {m} ({len(R['ctrl'])}) | {a_['ctrl'][None]:.1f} | {a_['dim'][None]:.1f} | {a_['ctrl'][0.3]:.1f} | {a_['dim'][0.3]:.1f} |"
            )
            S = {v: [stats(r[1]) for r in R[v]] for v in R}
            S = {v: {k: np.mean([p[k] for p in S[v]], 0) for k in S[v][0]} for v in S}
            c, d = S["ctrl"], S["dim"]
            for g, gm in (
                ("all", np.ones(N, bool)),
                ("IoU<=0.1", PI <= 0.1),
                ("IoU>0.3", PI > 0.3),
                ("IoU>0.5", PI > 0.5),
            ):
                base = gm & HASN
                k = base & (c["ok"] > 0) & (d["ok"] > 0)
                OUT2.append(
                    f"| {tag} | {m} | {g} | {100 * c['ok'][base].mean():.1f} | {100 * c['cor'][k].sum() / c['val'][k].sum():.1f} | {100 * d['cor'][k].sum() / d['val'][k].sum():.1f} | {rb(d['cor'], d['val'], c['cor'], c['val'], k)} | {100 * c['swap'][k].sum() / max(c['elig'][k].sum(), 1):.2f} | {100 * d['swap'][k].sum() / max(d['elig'][k].sum(), 1):.2f} | {rb(d['swap'], d['elig'], c['swap'], c['elig'], k)} | {rb(d['cw'], d['val'], c['cw'], c['val'], k)} |"
                )
            print(out[-1], flush=True)
except OutOfTime:
    print("PARTIAL - time budget used, run again", flush=True)
    raise SystemExit(0)
txt = "\n".join(out + OUT2) + "\n"
open("../records/e2e_apt36k_eval.md", "w").write(txt)
print(txt)
