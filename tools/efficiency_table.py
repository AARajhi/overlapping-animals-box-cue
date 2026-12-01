"""Efficiency table: parameters, GFLOPs, and (optional) speed.
Models are built from their configs with random weights - size and cost do not depend on training.
Run from C:\\poseproj\\mmpose in the mmpose env:
    python ../tools/efficiency_table.py -> params + GFLOPs only (CPU, about 1 minute, safe during training)
    python ../tools/efficiency_table.py fps -> also images/s on CPU and GPU, batch 1 (run when NO training is running)
Output: ../records/efficiency_table.csv / .md
"""

import csv, sys, time
import torch
from mmengine.config import Config
from mmengine.analysis import get_model_complexity_info
from mmpose.registry import MODELS
from mmpose.utils import register_all_modules

register_all_modules()
C = "../configs/"
NETS = [
    ("Lite-HRNet-18 (student)", C + "plain_lite-hrnet-18.py"),
    ("RTMPose-t", C + "rtmpose/plain_rtmpose-t.py"),
    ("RTMPose-s", C + "rtmpose/plain_rtmpose-s.py"),
    ("HRNet-W32", C + "plain_hrnet-w32.py"),
    ("ViTPose-B (teacher)", C + "teacher_vitpose-b.py"),
]


class W(torch.nn.Module):  # BasePoseEstimator.forward needs data_samples
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x):
        return self.m(x, None, mode="tensor")


FPS = len(sys.argv) > 1 and sys.argv[1] == "fps"


def speed(model, dev, n):
    model = model.to(dev)
    x = torch.randn(1, 3, 256, 256, device=dev)
    with torch.no_grad():
        for _ in range(10):
            model(x)
        if dev == "cuda":
            torch.cuda.synchronize()
        t = time.perf_counter()
        for _ in range(n):
            model(x)
        if dev == "cuda":
            torch.cuda.synchronize()
    return n / (time.perf_counter() - t)


H = ["model", "params (M)", "GFLOPs (256x256)"] + (["CPU img/s", "GPU img/s"] if FPS else [])
rows = []
for name, cfgf in NETS:
    try:
        cfg = Config.fromfile(cfgf)
        for k in ("init_cfg",):  # no pretrained download needed
            if k in cfg.model.get("backbone", {}):
                cfg.model.backbone.pop(k)
        cfg.model.pop("init_cfg", None)
        model = W(MODELS.build(cfg.model)).eval()
        params = sum(p.numel() for p in model.parameters()) / 1e6
        try:
            flops = (
                get_model_complexity_info(
                    model, input_shape=(3, 256, 256), show_table=False, show_arch=False
                )["flops"]
                / 1e9
            )
        except Exception as e:
            print(name, "FLOPs failed:", repr(e)[:200])
            flops = float("nan")
        r = [name, round(params, 2), round(flops, 2)]
        if FPS:
            r += [
                round(speed(model, "cpu", 30), 1),
                round(speed(model, "cuda", 200), 1) if torch.cuda.is_available() else "",
            ]
        rows.append(r)
        print(r, flush=True)
    except Exception as e:
        print(name, "FAILED:", repr(e)[:300], flush=True)
with open("../records/efficiency_table.csv", "w", newline="") as f:
    csv.writer(f).writerows([H] + rows)
open("../records/efficiency_table.md", "w").write(
    "\n".join(
        ["| " + " | ".join(H) + " |", "|" + "---|" * len(H)]
        + ["| " + " | ".join(map(str, r)) + " |" for r in rows]
    )
    + "\n"
)
print("saved ../records/efficiency_table.csv / .md")
