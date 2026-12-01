"""pilot B: does telling the pose model which animal is meant reduce identity swaps? No training.
For every animal of the APT-36K real-overlap test set (data/apt36k_overlap, 7,951 animals) a SAM mask is made and the
pixels outside the mask are dimmed; the pose models are then tested on these crops.
Mask prompts (SAM facebook/sam-vit-base, HF transformers, env sdgen - same model and calls as extract_ap10k_animal_bank.py):
  box ground-truth box only -> what a detector + SAM would give (realistic)
  oracle box + the animal's own labelled keypoints as positive points + keypoints of other animals inside the box
          as negative points -> upper bound on mask quality (uses ground truth)
Crops: square of side 1.3 x longer box side around the box centre (covers the whole region MMPose samples), clipped to
the image, longer side <= 512 px, jpeg 95. Three versions per animal with identical geometry:
  ctrl (unchanged), box_dim, orc_dim (outside the mask: 25 % image + 75 % mid-grey; mask dilated by 2 % of the box, soft edge)
One annotation file for all three: image id = annotation id = original annotation id; x0, y0, s stored to map back.
Run from C:\\poseproj\\mmpose in env sdgen: python ..\\tools\\apt36k_make_mask_test.py - device cuda (resumable)
      test without SAM/torch: python ../tools/apt36k_make_mask_test.py - fake - limit 40 - out <dir>
Output: data/apt36k_mask/images/{ctrl,box_dim,orc_dim}/<annid>.jpg, annotations/apt36k_mask_test.json, mask_quality.csv
"""

import argparse, csv, json, os, time
from collections import defaultdict
import cv2
import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--device", default="cuda")
p.add_argument("--limit", type=int, default=0)
p.add_argument("--out", default="data/apt36k_mask")
p.add_argument("--fake", action="store_true")
a = p.parse_args()
SRC = "data/apt36k_overlap"
gt = json.load(open(f"{SRC}/annotations/apt36k_overlap_test.json"))
imgs = {i["id"]: i for i in gt["images"]}
by = defaultdict(list)
for x in gt["annotations"]:
    by[x["image_id"]].append(x)
VAR = ("ctrl", "box_dim", "orc_dim")
GREY = np.array([104, 116, 124], np.float32)  # BGR of the ImageNet mean
for v in VAR:
    os.makedirs(f"{a.out}/images/{v}", exist_ok=True)
os.makedirs(f"{a.out}/annotations", exist_ok=True)
if not a.fake:
    import torch
    from transformers import SamModel, SamProcessor

    dev = torch.device(a.device)
    model = SamModel.from_pretrained("facebook/sam-vit-base").to(dev).eval()
    proc = SamProcessor.from_pretrained("facebook/sam-vit-base")

    def sam(rgb, box, pts=None, labels=None):
        kw = dict(input_boxes=[[box]], return_tensors="pt")
        with torch.no_grad():
            if pts is None:
                inp = proc(rgb, **kw)
            else:
                try:
                    inp = proc(
                        rgb, input_points=[[pts]], input_labels=[[labels]], **kw
                    )  # newer transformers: image / object / point levels
                except Exception:
                    inp = proc(rgb, input_points=[pts], input_labels=[labels], **kw)  # older transformers
            inp = inp.to(dev)
            out = model(**inp, multimask_output=True)
            masks = proc.image_processor.post_process_masks(
                out.pred_masks.cpu(), inp["original_sizes"].cpu(), inp["reshaped_input_sizes"].cpu()
            )[0][0]
            sc = out.iou_scores.cpu()[0, 0]
        return masks[int(sc.argmax())].numpy().astype(np.uint8), float(sc.max())

else:

    def sam(
        rgb, box, pts=None, labels=None
    ):  # geometry test only: ellipse in the box / hull of the positive points
        m = np.zeros(rgb.shape[:2], np.uint8)
        if pts is None:
            cv2.ellipse(
                m,
                (int((box[0] + box[2]) / 2), int((box[1] + box[3]) / 2)),
                (int((box[2] - box[0]) / 2.4), int((box[3] - box[1]) / 2.4)),
                0,
                0,
                360,
                1,
                -1,
            )
        else:
            q = np.array([pt for pt, l in zip(pts, labels) if l == 1], np.int32)
            if len(q) >= 3:
                cv2.fillConvexPoly(m, cv2.convexHull(q), 1)
                m = cv2.dilate(m, np.ones((41, 41), np.uint8))
            else:
                cv2.ellipse(
                    m,
                    (int((box[0] + box[2]) / 2), int((box[1] + box[3]) / 2)),
                    (int((box[2] - box[0]) / 3), int((box[3] - box[1]) / 3)),
                    0,
                    0,
                    360,
                    1,
                    -1,
                )
        return m, 1.0


def largest(m):
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
    return (lab == 1 + int(st[1:, cv2.CC_STAT_AREA].argmax())).astype(np.uint8) if n > 2 else m


def inside(m, pts):
    if not len(pts):
        return ""
    return round(
        float(
            np.mean(
                [
                    m[min(max(int(y), 0), m.shape[0] - 1), min(max(int(x), 0), m.shape[1] - 1)] > 0
                    for x, y in pts
                ]
            )
        ),
        3,
    )


ann_f = f"{a.out}/annotations/apt36k_mask_test.json"
q_f = f"{a.out}/mask_quality.csv"
OUT = (
    json.load(open(ann_f))
    if os.path.exists(ann_f)
    else dict(info=gt.get("info", {}), licenses=[], categories=gt["categories"], images=[], annotations=[])
)
done = {i["id"] for i in OUT["images"]}
newq = not os.path.exists(q_f)
qf = open(q_f, "a", newline="")
qw = csv.writer(qf)
if newq:
    qw.writerow(
        [
            "ann_id",
            "image_id",
            "maxiou",
            "mode",
            "sam_score",
            "mask_area_over_box",
            "own_kpts_inside",
            "other_kpts_in_box",
            "other_kpts_inside_mask",
        ]
    )
t0 = time.time()
n = 0
todo = [im for im in gt["images"] if any(x["id"] not in done for x in by[im["id"]])]
if a.limit:
    todo = todo[: a.limit]
for im in todo:
    img = cv2.imread(f"{SRC}/images/{im['file_name']}")
    if img is None:
        print("no image", im["file_name"])
        continue
    rgb = np.ascontiguousarray(img[:, :, ::-1])
    H, W = img.shape[:2]
    for x in by[im["id"]]:
        if x["id"] in done:
            continue
        bx, by_, bw, bh = x["bbox"]
        box = [float(bx), float(by_), float(bx + bw), float(by_ + bh)]
        K = np.array(x["keypoints"], float).reshape(-1, 3)
        own = K[K[:, 2] > 0, :2]
        oth = np.array(
            [
                k[:2]
                for o in by[im["id"]]
                if o is not x
                for k in np.array(o["keypoints"], float).reshape(-1, 3)
                if k[2] > 0 and box[0] <= k[0] <= box[2] and box[1] <= k[1] <= box[3]
            ]
        ).reshape(-1, 2)
        pts = own.tolist() + oth.tolist()
        labels = [1] * len(own) + [0] * len(oth)
        mb, sb = sam(rgb, box)
        mo, so = sam(rgb, box, pts, labels)
        mb, mo = largest(mb), largest(mo)
        for mode, m, s_ in (("box", mb, sb), ("oracle", mo, so)):
            qw.writerow(
                [
                    x["id"],
                    im["id"],
                    x["maxiou"],
                    mode,
                    round(s_, 3),
                    round(float(m.sum()) / max(bw * bh, 1), 3),
                    inside(m, own),
                    len(oth),
                    inside(m, oth),
                ]
            )
        S = 1.3 * max(bw, bh)
        cx, cy = bx + bw / 2, by_ + bh / 2
        x0, y0, x1, y1 = (
            int(max(0, np.floor(cx - S / 2))),
            int(max(0, np.floor(cy - S / 2))),
            int(min(W, np.ceil(cx + S / 2))),
            int(min(H, np.ceil(cy + S / 2))),
        )
        s = min(1.0, 512.0 / max(x1 - x0, y1 - y0))
        r = max(3, int(0.02 * max(bw, bh))) | 1

        def dim(m):
            mm = cv2.dilate(m[y0:y1, x0:x1], np.ones((r, r), np.uint8)).astype(np.float32)
            mm = cv2.GaussianBlur(mm, (0, 0), max(1.0, r / 3))[:, :, None]
            c = img[y0:y1, x0:x1].astype(np.float32)
            return np.clip(c * (mm + (1 - mm) * 0.25) + GREY * (1 - mm) * 0.75, 0, 255).astype(np.uint8)

        for v, c in (("ctrl", img[y0:y1, x0:x1]), ("box_dim", dim(mb)), ("orc_dim", dim(mo))):
            if s < 1:
                c = cv2.resize(c, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
            cv2.imwrite(f'{a.out}/images/{v}/{x["id"]}.jpg', c, [cv2.IMWRITE_JPEG_QUALITY, 95])
            ch, cw = c.shape[:2]
        K2 = K.copy()
        K2[:, 0] = np.where(K[:, 2] > 0, (K[:, 0] - x0) * s, 0)
        K2[:, 1] = np.where(K[:, 2] > 0, (K[:, 1] - y0) * s, 0)
        OUT["images"].append(
            dict(
                id=x["id"],
                file_name=f'{x["id"]}.jpg',
                width=cw,
                height=ch,
                video_id=x["video_id"],
                orig_image_id=im["id"],
                x0=x0,
                y0=y0,
                s=s,
            )
        )
        OUT["annotations"].append(
            dict(
                id=x["id"],
                image_id=x["id"],
                category_id=x["category_id"],
                iscrowd=0,
                num_keypoints=x["num_keypoints"],
                area=x["area"] * s * s,
                bbox=[(bx - x0) * s, (by_ - y0) * s, bw * s, bh * s],
                keypoints=[round(float(v), 2) for v in K2.ravel()],
                maxiou=x["maxiou"],
                video_id=x["video_id"],
            )
        )
        done.add(x["id"])
        n += 1
        if n % 200 == 0:
            json.dump(OUT, open(ann_f, "w"))
            qf.flush()
            print(f'{len(done)}/{len(gt["annotations"])} animals  {time.time() - t0:.0f}s', flush=True)
json.dump(OUT, open(ann_f, "w"))
qf.close()
print(
    "DONE" if len(done) == len(gt["annotations"]) else "PARTIAL",
    len(done),
    "animals;",
    n,
    "new;",
    f"{time.time() - t0:.0f}s",
)
# sample sheet for a visual check: 12 animals with MaxIoU > 0.3, columns ctrl | box_dim | orc_dim
pick = [x for x in OUT["annotations"] if x["maxiou"] > 0.3][
    :: max(1, len([x for x in OUT["annotations"] if x["maxiou"] > 0.3]) // 12)
][:12]
rows = []
for x in pick:
    tiles = [cv2.resize(cv2.imread(f'{a.out}/images/{v}/{x["id"]}.jpg'), (256, 256)) for v in VAR]
    rows.append(np.hstack(tiles))
if rows:
    sheet = np.vstack([np.hstack(rows[i : i + 2]) for i in range(0, len(rows) - len(rows) % 2, 2)])
    cv2.imwrite(f"{a.out}/mask_samples.jpg", sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])
    print("sample sheet:", f"{a.out}/mask_samples.jpg")
