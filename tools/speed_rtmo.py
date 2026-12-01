"""parameters, FLOPs (640x640) and network speed of RTMO-s, for the cost comparison with the two-stage pipeline.
Same method as speed_pipeline.py: random weights, median of 5 timed repeats after warm-up, GPU synchronised, batch 1.
Network forward only (backbone, neck, head; no decoding or NMS). Run from C:\\poseproj\\mmpose when nothing else uses the GPU:
python ../tools/speed_rtmo.py -> ../records/speed_rtmo.md"""

import statistics, time, traceback
import torch
from mmengine.config import Config
from mmpose.registry import MODELS
from mmpose.utils import register_all_modules

register_all_modules()
torch.backends.cudnn.benchmark = True


class W(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x):
        return self.m(x, None, mode="tensor")


def bench(model, dev, size):
    model = model.to(dev)
    x = torch.randn(1, 3, size, size, device=dev)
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
            reps.append(n / (time.perf_counter() - t))
    return round(statistics.median(reps), 1)


out = []
try:
    cfg = Config.fromfile("../configs/one-stage_rtmo-s.py")
    cfg.model.pop("init_cfg", None)
    if "init_cfg" in cfg.model.get("backbone", {}):
        cfg.model.backbone.pop("init_cfg")
    cfg.model.pop("data_preprocessor", None) if False else None
    model = W(MODELS.build(cfg.model)).eval()
    par = round(sum(p.numel() for p in model.parameters()) / 1e6, 3)
    try:
        from mmengine.analysis import get_model_complexity_info

        fl = round(
            get_model_complexity_info(
                model.to("cpu"), inputs=(torch.randn(1, 3, 640, 640),), show_table=False, show_arch=False
            )["flops"]
            / 1e9,
            3,
        )
    except Exception as e:
        fl = "n/a (" + repr(e)[:120] + ")"
    g = bench(model, "cuda", 640)
    c = bench(model, "cpu", 640)
    out += [
        "| model | parameters (M) | GFLOPs (640x640) | GPU frames/s | CPU frames/s |",
        "|---|---|---|---|---|",
        f"| RTMO-s | {par} | {fl} | {g} | {c} |",
        f"\nGPU: {torch.cuda.get_device_name(0)}; torch {torch.__version__}; CPU threads {torch.get_num_threads()}. Network forward only, batch 1, random weights.",
    ]
except Exception:
    out.append("FAILED:\n" + traceback.format_exc())
txt = "\n".join(out) + "\n"
open("../records/speed_rtmo.md", "w").write(txt)
print(txt)
