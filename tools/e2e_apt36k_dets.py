"""Detected boxes for the real-overlap end-to-end test: runs a YOLO detector on the APT-36K overlap frames.
Env: conda `yolo`. Run from C:\\poseproj\\mmpose:
  python ..\\tools\\e2e_apt36k_dets.py - weights work_dirs/YOLO/D1_det_amodal/weights/best.pt - tag D1
Output: work_dirs/E2E_APT/dets/<tag>.json (COCO detection results: image_id, bbox [x,y,w,h], score, category_id=1)
Settings as in yolo_make_bbox_file.py: imgsz 640, NMS IoU 0.6, max 20 boxes per image; conf 0.05.
"""

import argparse, json, os
from ultralytics import YOLO

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--weights", required=True)
    p.add_argument("--tag", required=True)
    p.add_argument("--conf", type=float, default=0.05)
    p.add_argument("--iou", type=float, default=0.6)
    p.add_argument("--max_det", type=int, default=20)
    p.add_argument("--imgsz", type=int, default=640)
    a = p.parse_args()
    os.makedirs("work_dirs/E2E_APT/dets", exist_ok=True)
    fn = f"work_dirs/E2E_APT/dets/{a.tag}.json"
    if os.path.exists(fn):
        print("already done:", fn)
        raise SystemExit(0)
    gt = json.load(
        open(os.environ.get("SRC_JSON", "data/apt36k_overlap/annotations/apt36k_overlap_test.json"))
    )
    m = YOLO(a.weights)
    out = []
    IMG = os.environ.get("IMG_DIR", "data/apt36k_overlap/images")  # env overrides: APTv2
    paths = [(im["id"], f"{IMG}/{im['file_name']}") for im in gt["images"]]
    for i in range(0, len(paths), 32):
        chunk = paths[i : i + 32]
        for (iid, _), r in zip(
            chunk,
            m.predict(
                [q for _, q in chunk], imgsz=a.imgsz, conf=a.conf, iou=a.iou, max_det=a.max_det, verbose=False
            ),
        ):
            for (x1, y1, x2, y2), sc in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()):
                out.append(
                    {
                        "image_id": iid,
                        "category_id": 1,
                        "score": float(sc),
                        "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
                    }
                )
        if (i // 32) % 20 == 0:
            print(f"{i + len(chunk)} / {len(paths)} frames, {len(out)} boxes", flush=True)
    json.dump(out, open(fn, "w"))
    print("saved", fn, len(out), "boxes on", len(paths), "frames")
