"""Efficiency table. Part 1 (mmpose env): parameters, FLOPs (256x256) and speed of the pose
networks, plain and with the box channel. Method as speed_retest.py (random weights, median of 5 timed repeats after warm-up,
GPU synchronised). Batch 1 and batch 4 (= a frame with 4 animals). Part 2 (yolo env): speed_det_1120.py (detector).
Run from C:\\poseproj\\mmpose when nothing else uses the GPU: python ../tools/speed_pipeline.py -> ../records/speed_pipeline_pose.md
"""

import statistics, time
import torch
from mmengine.config import Config
from mmpose.registry import MODELS
from mmpose.utils import register_all_modules

register_all_modules()
torch.backends.cudnn.benchmark = True
C = "../configs/"
NETS = [
    ("Lite-HRNet-18", C + "plain_lite-hrnet-18.py", 3),
    ("MobileNetV2", C + "base_mobilenetv2.py", 3),
    ("MobileNetV2 + box channel", C + "base_mobilenetv2-neighbour-box.py", 4),
    ("RTMPose-t", C + "rtmpose/plain_rtmpose-t.py", 3),
    ("RTMPose-t + box channel", C + "rtmpose/neighbour-box_rtmpose-t.py", 4),
    ("RTMPose-s", C + "rtmpose/plain_rtmpose-s.py", 3),
    ("RTMPose-s + box channel", C + "rtmpose/neighbour-box_rtmpose-s.py", 4),
    ("HRNet-W32", C + "plain_hrnet-w32.py", 3),
    ("ViTPose-B", C + "teacher_vitpose-b.py", 3),
]


class W(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x):
        return self.m(x, None, mode="tensor")


def bench(model, dev, bs, ch):
    model = model.to(dev)
    x = torch.randn(bs, ch, 256, 256, device=dev)
    reps = []
    sync = (lambda: torch.cuda.synchronize()) if dev == "cuda" else (lambda: None)
    with torch.no_grad():
        for _ in range(20 if dev == "cuda" else 3):
            model(x)
        sync()
        for _ in range(5):
            n = 0
            t = time.perf_counter()
            while n < 3 or time.perf_counter() - t < (1.0 if dev == "cuda" else 2.0):
                model(x)
                sync()
                n += 1
            reps.append(n * bs / (time.perf_counter() - t))
    return round(statistics.median(reps), 1)


def flops(model, ch):
    try:
        from mmengine.analysis import get_model_complexity_info

        r = get_model_complexity_info(
            model.to("cpu"), inputs=(torch.randn(1, ch, 256, 256),), show_table=False, show_arch=False
        )
        return round(r["flops"] / 1e9, 3)
    except Exception as e:
        print("   FLOPs failed:", repr(e)[:200], flush=True)
        return "n/a"


H = ["model", "parameters (M)", "GFLOPs", "GPU b1 img/s", "GPU b4 img/s", "GPU b32 img/s", "CPU b1 img/s"]
rows = []
for name, cfgf, ch in NETS:
    try:
        cfg = Config.fromfile(cfgf)
        if "init_cfg" in cfg.model.get("backbone", {}):
            cfg.model.backbone.pop("init_cfg")
        cfg.model.pop("init_cfg", None)
        model = W(MODELS.build(cfg.model)).eval()
        r = [
            name,
            round(sum(p.numel() for p in model.parameters()) / 1e6, 3),
            flops(model, ch),
            bench(model, "cuda", 1, ch),
            bench(model, "cuda", 4, ch),
            bench(model, "cuda", 32, ch),
            bench(model, "cpu", 1, ch),
        ]
        rows.append(r)
        print(r, flush=True)
    except Exception as e:
        print(name, "FAILED:", repr(e)[:300], flush=True)
txt = "\n".join(
    ["| " + " | ".join(H) + " |", "|" + "---|" * len(H)]
    + ["| " + " | ".join(map(str, r)) + " |" for r in rows]
)
txt += f"\n\n256x256 crops. GPU: {torch.cuda.get_device_name(0)}; torch {torch.__version__}; CPU threads {torch.get_num_threads()}.\n"
open("../records/speed_pipeline_pose.md", "w").write(txt)
print(txt)
