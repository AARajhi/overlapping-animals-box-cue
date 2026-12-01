"""Data for Figure 3 (threshold curves) from the cache of compute_statistics.py. Run from mmpose after that script. Output: ../records/fig3_data.json"""

import json, pickle, glob, numpy as np

gt = json.load(open("data/apt36k_overlap/annotations/apt36k_overlap_test.json"))
MI = np.array([a["maxiou"] for a in gt["annotations"]])
TB = dict(
    plain="ctrl/E04s_rtmpose-s",
    empty="ctrl/R04snb0",
    random="randch/R08rand",
    centre="ownch/R09ctr",
    wrongsize="ownch/R10ws",
    own="ownch/R04sown",
    ownjit="ownch/R06ownJ",
    nb="nbch_d1/R04snbE",
    nb_gt="nbch_gt/R04snbE",
    norule_gt="nbch_gt/R07nbK",
    norule_d1="nbch_d1/R07nbK",
)


def load(v):
    a, b = v.split("/")
    fs = [
        f
        for f in glob.glob(
            "../records/cache_final_1127_apt36k/st_work_dirs_APT36K_mask_%s_%s*_preds.keypoints.json.pkl"
            % (a, b)
        )
        if f.split("_" + a + "_")[1].replace("_preds.keypoints.json.pkl", "")
        in (b, b + "_s0r", b + "_seed1", b + "_seed2")
    ]
    return [pickle.load(open(f, "rb")) for f in sorted(fs)]


S = {k: load(v) for k, v in TB.items()}
out = {
    "n": {k: len(v) for k, v in S.items()},
    "thr": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7],
    "animals": [],
    "pck": {k: [] for k in S},
    "wa": {k: [] for k in S},
}
for t in out["thr"]:
    g = MI > t
    out["animals"].append(int(g.sum()))
    for k, per in S.items():
        out["pck"][k].append(float(np.mean([100 * p["cor"][g].sum() / p["val"][g].sum() for p in per])))
        out["wa"][k].append(float(np.mean([100 * p["swap"][g].sum() / p["elig"][g].sum() for p in per])))
json.dump(out, open("../records/fig3_data.json", "w"))
print(json.dumps(out))
