"""Final statistics for the manuscript: ONE script, fixed random seed, all models. Overlap definition A (maxiou).
PCK@0.1 and wrong-animal rate per model and seed; seed-aware paired bootstrap (videos and training seeds resampled, B draws, seed 0);
primary family (fixed before this run, see prim) with Holm correction; secondary comparisons unadjusted; pipeline: found animals + keypoint AP.
DS=apt36k (default) or aptv2. CPU; cached per prediction file; budget seconds per call - run again until done.
Run from C:\\poseproj\\mmpose: python ../tools/compute_statistics.py (RE = root of the RTMO crops) Output: ../records/stats_final_<DS>_1127.md
"""

import os, sys, json, pickle, time, contextlib, io
import numpy as np

DS = os.environ.get("DS", "apt36k")
BUD = float(os.environ.get("BUDGET", "140"))
T0 = time.time()
RE = os.environ.get("RE", "D:/poseproj_data/apt36k_e2e/RTMO_O01A")
B = int(os.environ.get("NB", "2000"))
src = open("../tools/error_breakdown.py").read().split("RS = (0.05, 0.1, 0.2)")[0]
if DS == "aptv2":
    src = src.replace(
        "data/apt36k_overlap/annotations/apt36k_overlap_test.json",
        "data/aptv2_overlap/annotations/aptv2_overlap_test_newclips.json",
    ).replace(
        "data/apt36k_mask/annotations/apt36k_mask_test.json",
        "data/aptv2_mask/annotations/aptv2_mask_test.json",
    )
exec(src)
MI = np.array([a["maxiou"] for a in anns])
MS = "work_dirs/APT36K_mask" if DS == "apt36k" else "work_dirs/APTV2_mask"
E2 = "work_dirs/E2E_APT/D2"
ER = "work_dirs/E2E_APT/RTMO_O01A"
CACHE = f"../records/cache_final_1127_{DS}"
os.makedirs(CACHE, exist_ok=True)
sepA = np.linalg.norm(G[:, :, :2] - GN[:, :, :2], axis=2) / L[:, None]


def st(K):
    P = np.nan_to_num(K[:, :, :2])
    ok = ~np.isnan(K[:, 0, 0])
    val = VIS & ok[:, None]
    dA = np.linalg.norm(P - G[:, :, :2], axis=2) / L[:, None]
    dN = np.linalg.norm(P - GN[:, :, :2], axis=2) / LN[:, None]
    wrong = val & (dA >= 0.1)
    elig = val & (GN[:, :, 2] > 0) & (sepA >= 0.2) & HASN[:, None]
    swap = elig & wrong & (dN < 0.1)
    f_ = lambda z: z.sum(1).astype(float)
    return dict(
        ok=ok.astype(float),
        val=f_(val),
        cor=f_(val & ~wrong),
        elig=f_(elig),
        swap=f_(swap),
        allv=f_(VIS),
        any=(swap.sum(1) > 0).astype(float),
        has=(elig.sum(1) > 0).astype(float),
    )


def files(root, m):
    s0 = f"{root}/{m}_s0r/preds.keypoints.json"
    s0 = s0 if os.path.exists(s0) else f"{root}/{m}/preds.keypoints.json"
    return [
        f for f in [s0] + [f"{root}/{m}_seed{s}/preds.keypoints.json" for s in (1, 2)] if os.path.exists(f)
    ]


K_er = lambda f: K_e2e(f, RE + "/annotations/e2e_test.json")
TB = dict(
    plain="ctrl/E04s_rtmpose-s",
    empty="ctrl/R04snb0",
    random="randch/R08rand",
    centre="ownch/R09ctr",
    own="ownch/R04sown",
    ownjit="ownch/R06ownJ",
    signed="nbch_d1/R05sg",
    signed_none="nbch_none/R05sg",
    everystage="nbch_d1/R05ms",
    distill="nbch_d1/R11snbE",
    darken="d1box_dim/E04s_rtmpose-s",
    wrongsize="ownch/R10ws",
    os_plain="ctrl/E04os",
    sy_plain="ctrl/E04sy",
    nb="nbch_d1/R04snbE",
    nb_gt="nbch_gt/R04snbE",
    nb_none="nbch_none/R04snbE",
    nb_noempty="nbch_d1/R04snb",
    norule_gt="nbch_gt/R07nbK",
    norule_d1="nbch_d1/R07nbK",
    noshift="ctrl/E05ns",
    oversample="nbch_d1/R05os",
    synthetic="nbch_d1/R05sy",
    buctd="ppch_rtmo/B01",
    buctd_none="ppch_none/B01",
    buctd_real="ppch_rtmo/B02",
    hrnet="ctrl/E09_hrnet-w32",
    vitpose="ctrl/E06_teacher",
    hrnet_nb="nbch_d1/H01",
    hrnet_nb_gt="nbch_gt/H01",
    hrnet_nb_none="nbch_none/H01",
    litehrnet="ctrl/E08",
    rtm_m="ctrl/E04m",
    rtm_m_nb="nbch_d1/R04mnbE",
    rtm_t="ctrl/E04t_rtmpose-t",
    rtm_t_nb="nbch_d1/R04tnb",
    mnv2="ctrl/M11b",
    mnv2_nb="nbch_d1/N11b",
)
M = {k: (K_crop, files(MS, v)) for k, v in TB.items()}
EM = {}
if DS == "apt36k":
    EP = dict(
        e_plain="ctrl/E04s_rtmpose-s",
        e_nb="nbch/R04snbE",
        e_own="ownch/R04sown",
        e_ownjit="ownch/R06ownJ",
        e_signed="nbch/R05sg",
        e_centre="ownch/R09ctr",
        e_wrongsize="ownch/R10ws",
        e_os_plain="ctrl/E04os",
        e_sy_plain="ctrl/E04sy",
        e_random="randch/R08rand",
        e_noshift="ctrl/E05ns",
        e_oversample="nbch/R05os",
        e_synthetic="nbch/R05sy",
        e_hrnet="ctrl/E09_hrnet-w32",
        e_hrnet_nb="nbch/H01",
        e_vitpose="ctrl/E06_teacher",
        e_rtm_m="ctrl/E04m",
        e_rtm_m_nb="nbch/R04mnbE",
    )
    EM = {k: (K_e2e, files(E2, v)) for k, v in EP.items()}
    if os.path.exists(RE + "/annotations/e2e_test.json"):
        EM.update(
            {
                "rt_plain": (K_er, files(ER + "/ctrl", "E04s_rtmpose-s")),
                "rt_nb": (K_er, files(ER + "/nbch", "R04snbE")),
                "rt_buctd": (K_er, files(ER + "/ppch", "B01")),
                "rt_buctd_real": (K_er, files(ER + "/ppch", "B02")),
            }
        )
    M.update(EM)


def cached(tag, f, fn):
    cf = f"{CACHE}/{tag}_" + f.replace("/", "_").replace(":", "") + ".pkl"
    if os.path.exists(cf):
        return pickle.load(open(cf, "rb"))
    if time.time() - T0 > BUD:
        print("OUT OF TIME - run again")
        sys.exit(0)
    r = fn(f)
    pickle.dump(r, open(cf, "wb"))
    return r


S = {k: [cached("st", f, lambda f: st(fn(f))) for f in fs] for k, (fn, fs) in M.items() if fs}
# models trained on AP-10K + one half of the APT-36K overlap set (two-fold cross-validation over source videos).
# APT-36K: every animal is scored by the model that did NOT see its fold (model 'a' trained with fold A -> animals of fold B). APTv2 (unseen by both): mean of the two models.
CVM = dict(
    cv_plain=(MS + "/ctrl", "T01"),
    cv_nb=(MS + "/nbch_d1", "T02"),
    cv_nb_gt=(MS + "/nbch_gt", "T02"),
    cv_nb_none=(MS + "/nbch_none", "T02"),
)
if DS == "apt36k":
    CVM.update(e_cv_plain=(E2 + "/ctrl", "T01"), e_cv_nb=(E2 + "/nbch", "T02"))
    _F = json.load(open("../records/apt36k_folds_1127.json"))["ann_fold"]
    FOLD = np.array([_F[str(a["id"])] for a in anns])
for k, (root, tag) in CVM.items():
    fn = K_e2e if k.startswith("e_") else K_crop
    fa, fb = files(root, tag + "a"), files(root, tag + "b")
    per = []
    for f1, f2 in zip(fa, fb):
        s1, s2 = cached("st", f1, lambda f: st(fn(f))), cached("st", f2, lambda f: st(fn(f)))
        per.append(
            {q: (np.where(FOLD == "B", s1[q], s2[q]) if DS == "apt36k" else (s1[q] + s2[q]) / 2) for q in s1}
        )
    if per:
        S[k] = per
AP = {}
if DS == "apt36k":
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    def cocogt(mask):
        g = json.loads(json.dumps(gt))
        for k, a in enumerate(g["annotations"]):
            a["category_id"] = 1
            a["iscrowd"] = 0 if mask is None or mask[k] else 1
        g["categories"] = [{"id": 1, "name": "animal"}]
        with contextlib.redirect_stdout(io.StringIO()):
            c = COCO()
            c.dataset = g
            c.createIndex()
        return c

    CG = {}
    EIS = {}

    def ap_crops(ej):
        def f_(f):
            if not CG:
                CG.update({"all": cocogt(None), ">0.3": cocogt(MI > 0.3), ">0.5": cocogt(MI > 0.5)})
            if ej not in EIS:
                EIS[ej] = {i["id"]: i for i in json.load(open(ej))["images"]}
            P = []
            for p in json.load(open(f)):
                i = EIS[ej][p["image_id"]]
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
            r = {}
            for k, c in CG.items():
                with contextlib.redirect_stdout(io.StringIO()):
                    ev = COCOeval(c, c.loadRes(P), "keypoints")
                    ev.params.kpt_oks_sigmas = SIG
                    ev.evaluate()
                    ev.accumulate()
                    ev.summarize()
                r[k] = 100 * ev.stats[0]
            return r

        return f_

    for k, (fn, fs) in EM.items():
        if fs:
            AP[k] = [
                cached(
                    "ap",
                    f,
                    ap_crops(
                        (RE if k.startswith("rt_") else "data/apt36k_e2e/D2") + "/annotations/e2e_test.json"
                    ),
                )
                for f in fs
            ]
uv = np.unique(vid)
vi = np.searchsorted(uv, vid)
rng = np.random.default_rng(0)
W = rng.multinomial(len(uv), np.ones(len(uv)) / len(uv), size=B).astype(float)
mean = lambda per, k: np.mean([p[k] for p in per], 0)


def boot(pa, pb, key, den, g):
    m = g & (mean(pa, "ok") > 0) & (mean(pb, "ok") > 0)

    def draw(per):
        n = len(per)
        Mn = np.stack([W @ np.bincount(vi[m], weights=p[key][m], minlength=len(uv)) for p in per], 1)
        Md = np.stack([W @ np.bincount(vi[m], weights=p[den][m], minlength=len(uv)) for p in per], 1)
        sel = rng.integers(0, n, (B, n))
        return np.take_along_axis(Mn, sel, 1).mean(1) / np.maximum(
            np.take_along_axis(Md, sel, 1).mean(1), 1e-9
        )

    d = 100 * (draw(pa) - draw(pb))
    r = lambda per: 100 * mean(per, key)[m].sum() / max(mean(per, den)[m].sum(), 1e-9)
    p = max(2 * min((d <= 0).mean(), (d >= 0).mean()), 1.0 / B)
    return r(pa) - r(pb), np.percentile(d, 2.5), np.percentile(d, 97.5), min(p, 1.0)


ISO = MI <= 0.1
GR = (("isolated", ISO), (">0.3", MI > 0.3), (">0.5", MI > 0.5))
sd = lambda z: f" ± {np.std(z, ddof=1):.1f}" if len(z) > 1 else ""
out = [
    f"# FINAL statistics, {DS}, overlap definition A. Animals: isolated {int(ISO.sum())}, > 0.3 {int((MI > 0.3).sum())}, > 0.5 {int((MI > 0.5).sum())}; clips {len(uv)}; {B} bootstrap draws, random seed 0 (27 Nov 2026)\n",
    "## 1. Values per model: mean over seeds ± sd (per-seed values in brackets). e_ = our detector, rt_ = RTMO-s boxes; PCK and wrong-animal on animals with a prediction\n",
    "| model | seeds | found % >0.3 | PCK isolated | PCK >0.3 | PCK >0.5 | wrong-animal >0.3 | wrong-animal >0.5 | animals >0.3 with >=1 wrong-animal keypoint % | PCK >0.3, missing = wrong |",
    "|" + "---|" * 10,
]
for k, per in S.items():
    v = lambda key, den, g: [
        100 * p[key][g & (p["ok"] > 0)].sum() / max(p[den][g & (p["ok"] > 0)].sum(), 1e-9) for p in per
    ]
    c = lambda z: (
        f"{np.mean(z):.1f}{sd(z)} ({', '.join(f'{x:.1f}' for x in z)})" if len(z) > 1 else f"{z[0]:.1f}"
    )
    out.append(
        f"| {k} | {len(per)} | {np.mean([100 * p['ok'][MI > 0.3].mean() for p in per]):.1f} | {c(v('cor', 'val', ISO))} | {c(v('cor', 'val', MI > 0.3))} | {c(v('cor', 'val', MI > 0.5))} | {c(v('swap', 'elig', MI > 0.3))} | {c(v('swap', 'elig', MI > 0.5))} | {np.mean(v('any', 'has', MI > 0.3)):.1f} | {np.mean([100 * p['cor'][MI > 0.3].sum() / p['allv'][MI > 0.3].sum() for p in per]):.1f} |"
    )
PRIM = [
    ("own", "plain"),
    ("nb", "plain"),
    ("centre", "plain"),
    ("empty", "plain"),
    ("random", "plain"),
    ("noshift", "plain"),
    ("hrnet", "plain"),
    ("vitpose", "plain"),
    ("hrnet_nb", "hrnet"),
    ("e_nb", "e_plain"),
    ("rt_nb", "rt_plain"),
]
SEC = [
    ("nb_gt", "plain"),
    ("nb_none", "plain"),
    ("nb_noempty", "plain"),
    ("ownjit", "plain"),
    ("signed", "own"),
    ("centre", "own"),
    ("norule_gt", "nb_gt"),
    ("norule_d1", "nb"),
    ("oversample", "nb"),
    ("synthetic", "nb"),
    ("buctd", "plain"),
    ("buctd", "nb"),
    ("buctd_real", "buctd"),
    ("buctd_none", "plain"),
    ("hrnet_nb_gt", "hrnet"),
    ("hrnet_nb_none", "hrnet"),
    ("litehrnet", "plain"),
    ("rtm_m", "plain"),
    ("rtm_m_nb", "rtm_m"),
    ("rtm_t_nb", "rtm_t"),
    ("mnv2_nb", "mnv2"),
    ("e_own", "e_plain"),
    ("e_signed", "e_plain"),
    ("e_centre", "e_plain"),
    ("e_random", "e_plain"),
    ("e_noshift", "e_plain"),
    ("e_oversample", "e_nb"),
    ("e_synthetic", "e_nb"),
    ("e_hrnet_nb", "e_hrnet"),
    ("e_rtm_m_nb", "e_rtm_m"),
    ("rt_buctd", "rt_nb"),
    ("rt_buctd", "rt_plain"),
    ("rt_buctd_real", "rt_buctd"),
    ("rt_nb", "e_nb"),
    ("rt_plain", "e_plain"),
    ("signed", "plain"),
    ("signed_none", "plain"),
    ("norule_gt", "plain"),
    ("norule_d1", "plain"),
    ("e_ownjit", "e_plain"),
    ("e_hrnet", "e_plain"),
    ("e_vitpose", "e_plain"),
    ("e_rtm_m", "e_plain"),
    ("buctd_real", "plain"),
    ("everystage", "nb"),
    ("distill", "nb"),
    ("darken", "nb"),
    ("darken", "plain"),
    ("wrongsize", "plain"),
    ("wrongsize", "own"),
    ("wrongsize", "centre"),
    ("os_plain", "plain"),
    ("sy_plain", "plain"),
    ("cv_plain", "plain"),
    ("cv_nb", "cv_plain"),
    ("cv_nb_gt", "cv_plain"),
    ("cv_nb_none", "cv_plain"),
    ("cv_nb", "nb"),
    ("cv_nb", "own"),
    ("e_wrongsize", "e_plain"),
    ("e_os_plain", "e_plain"),
    ("e_sy_plain", "e_plain"),
    ("e_cv_plain", "e_plain"),
    ("e_cv_nb", "e_cv_plain"),
    ("e_cv_nb", "e_nb"),
]
rows = []
for fam, L_ in (("primary", PRIM), ("secondary", SEC)):
    for a, b in L_:
        if a in S and b in S:
            for gn, g in GR[1:]:
                for mn, key, den in (("PCK", "cor", "val"), ("wrong-animal", "swap", "elig")):
                    rows.append(
                        [fam, a, b, gn, mn, len(S[a]), len(S[b])] + list(boot(S[a], S[b], key, den, g))
                    )
pi = [i for i, r in enumerate(rows) if r[0] == "primary"]
order = sorted(pi, key=lambda i: rows[i][-1])
adj = {}
run = 0.0
for rank, i in enumerate(order):
    run = max(run, min(1.0, (len(order) - rank) * rows[i][-1]))
    adj[i] = run
out += [
    f'\n## 2. Differences (first minus second), seed-aware paired bootstrap. PRIMARY family = {len(set((r[1], r[2]) for r in rows if r[0] == "primary"))} comparisons x 2 overlap groups x 2 measures = {len(pi)} tests, Holm-corrected; secondary comparisons unadjusted\n',
    "| family | comparison | group | measure | seeds | difference [95% CI] | p | p Holm | significant (Holm 0.05) |",
    "|" + "---|" * 9,
]
for i, r in enumerate(rows):
    out.append(
        f"| {r[0]} | {r[1]} - {r[2]} | {r[3]} | {r[4]} | {r[5]} vs {r[6]} | {r[7]:+.2f} [{r[8]:+.2f}, {r[9]:+.2f}] | {r[10]:.4f} | "
        + (f"{adj[i]:.4f} | {'yes' if adj[i] < 0.05 else 'no'} |" if i in adj else "- | - |")
    )
if AP:
    out += [
        "\n## 3. Keypoint AP of complete systems (class-agnostic, AP-10K sigmas), mean ± sd over seeds\n",
        "| system | seeds | AP all | AP >0.3 | AP >0.5 | per seed (all) | per seed (>0.3) |",
        "|" + "---|" * 7,
    ]
    for k, per in AP.items():
        c = lambda g: [p[g] for p in per]
        out.append(
            f"| {k} | {len(per)} | "
            + " | ".join(f"{np.mean(c(g)):.1f}{sd(c(g))}" for g in ("all", ">0.3", ">0.5"))
            + " | "
            + ", ".join(f"{x:.1f}" for x in c("all"))
            + " | "
            + ", ".join(f"{x:.1f}" for x in c(">0.3"))
            + " |"
        )
txt = "\n".join(out) + "\nDONE\n"
open(f"../records/stats_final_{DS}_1127.md", "w").write(txt)
print(txt[-200:])
