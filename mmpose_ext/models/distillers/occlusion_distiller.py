# Local addition. Not part of MMPose 1.3.2.
# Occlusion-aware distillation (E11): the frozen teacher sees the clean crop, the student sees the same
# crop with a real object pasted on it (pascal VOC cut-out, same bank/size as E13's RandomObjectOcclusion).
# The teacher therefore tells the student where the hidden keypoints are.
#   loss = loss_kpt(student(occluded), GT, visible kpts)
#        + hm_kd_weight * MSE(student(occluded), teacher(clean)), all 17 kpts,
#          weight 1 + hidden_kd_extra for keypoints whose teacher peak lies under the occluder.
# Occlusion is applied on the GPU after normalisation, so teacher and student get pixel-identical crops
# except for the occluder.
# teacher_input='occluded' -> the teacher sees the same occluded crop as the student
# (no privileged clean view). Default 'clean' = unchanged E11/E11b/E11c behaviour (same random stream).
# animal_bank = AP-10K-train animal cut-outs with keypoints
# (extract_ap10k_animal_bank.py). With probability animal_p a same-family (p 0.7) animal is pasted standing on the
# ground (height 0.6-1.6 x target, like the animal test set v2); its keypoints become negative instances:
# loss_neg = neg_weight * mean((student - teacher)^2 * G_neg), G_neg = Gaussian at the pasted animal's keypoint k on
# channel k -> 'this nose is the other animal's'. Defaults (animal_bank=None, neg_weight=0) = old behaviour.
import glob
import os
import random

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from mmpose.evaluation.functional import pose_pck_accuracy
from mmpose.registry import MODELS
from mmpose.utils.tensor_utils import to_numpy

from .heatmap_distiller import HeatmapDistiller


@MODELS.register_module()
class OcclusionAwareDistiller(HeatmapDistiller):

    def __init__(
        self,
        *args,
        occluder_dir="data/occluders_voc",
        occ_prob=1.0,
        area_range=(0.04, 0.16),
        max_occluders=1500,
        hidden_kd_extra=0.0,
        occ_seed=0,
        occ_pattern="*.png",
        occ_classes=None,
        occ_mode="random",
        level_range=(0.7, 1.3),
        hang_p=0.25,
        tries=10,
        teacher_input="clean",
        animal_bank=None,
        animal_p=0.5,
        same_family_p=0.7,
        animal_hfrac=(0.6, 1.6),
        neg_weight=0.0,
        neg_sigma=2.0,
        animal_max_hidden=0.6,
        animal_fallback=True,
        rgb_mean=(123.675, 116.28, 103.53),
        rgb_std=(58.395, 57.12, 57.375),
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        files = sorted(glob.glob(os.path.join(occluder_dir, occ_pattern)))
        if occ_classes is not None:  # ADE bank (30 Oct): keep only the listed classes
            files = [f for f in files if os.path.basename(f)[:-4].rsplit("_", 1)[1] in occ_classes]
        assert files, f"no occluders in {occluder_dir}"
        rng = np.random.RandomState(occ_seed)
        if len(files) > max_occluders:
            files = sorted(rng.choice(files, max_occluders, replace=False))
        occ = []
        for f in files:
            bgra = cv2.imread(f, cv2.IMREAD_UNCHANGED)
            rgba = np.concatenate([bgra[:, :, 2::-1], bgra[:, :, 3:4]], axis=2)
            occ.append(
                torch.from_numpy(np.ascontiguousarray(rgba)).permute(2, 0, 1).contiguous()
            )  # uint8 4xHxW
        self.occ = occ
        # scene mode (v3, 31 Oct): per-class lists for occluder_placement.scene_place (E11c)
        self.occ_mode, self.level_range, self.hang_p, self.tries = occ_mode, level_range, hang_p, tries
        self.occ_cls = {}
        for f, t in zip(files, occ):
            self.occ_cls.setdefault(os.path.basename(f)[:-4].rsplit("_", 1)[1], []).append(t)
        self.occ_prob, self.area_range, self.hidden_kd_extra = occ_prob, area_range, hidden_kd_extra
        assert teacher_input in ("clean", "occluded"), teacher_input
        self.teacher_input = teacher_input
        # E16: animal bank with keypoints
        self.animal_p, self.same_family_p, self.animal_hfrac, self.neg_weight, self.neg_sigma = (
            animal_p,
            same_family_p,
            animal_hfrac,
            neg_weight,
            neg_sigma,
        )
        self.animal_max_hidden, self.animal_fallback = (
            animal_max_hidden,
            animal_fallback,
        )  # v2 (5 Nov): stricter cap, no 'keep last' when False
        self.animals, self.animals_by_family, self.cat2family = [], {}, {}
        if animal_bank:
            import json

            bank = json.load(open(os.path.join(animal_bank, "bank.json")))
            for name, e in sorted(bank.items()):
                bgra = cv2.imread(os.path.join(animal_bank, name), cv2.IMREAD_UNCHANGED)
                if bgra is None or bgra.shape[2] != 4:
                    continue
                rgba = np.concatenate([bgra[:, :, 2::-1], bgra[:, :, 3:4]], axis=2)
                t = torch.from_numpy(np.ascontiguousarray(rgba)).permute(2, 0, 1).contiguous()
                k = np.array(e["kpts"], dtype=np.float32).reshape(-1, 3)
                self.animals.append((t, k, e["family"]))
                self.animals_by_family.setdefault(e["family"], []).append(len(self.animals) - 1)
                self.cat2family[int(e["category_id"])] = e["family"]
            assert self.animals, f"empty animal bank {animal_bank}"
        self.FLIP = [1, 0, 2, 3, 4, 8, 9, 10, 5, 6, 7, 14, 15, 16, 11, 12, 13]
        self.register_buffer("_mean", torch.tensor(rgb_mean).view(3, 1, 1), persistent=False)
        self.register_buffer("_std", torch.tensor(rgb_std).view(3, 1, 1), persistent=False)

    def _paste(self, out, alpha, b, o, s, x0, y0, flip):
        """Alpha-blend uint8 rgba tensor o (4,h,w) scaled by s at (x0, y0) into sample b (in place)."""
        _, H, W = out.shape[1:]
        oh, ow = max(2, int(o.shape[1] * s)), max(2, int(o.shape[2] * s))
        X0, Y0, X1, Y1 = max(0, x0), max(0, y0), min(W, x0 + ow), min(H, y0 + oh)
        if X1 <= X0 or Y1 <= Y0:
            return False
        o = F.interpolate(
            o.to(out.device, non_blocking=True).float()[None],
            size=(oh, ow),
            mode="bilinear",
            align_corners=False,
        )[0]
        if flip:
            o = o.flip(-1)
        o = o[:, Y0 - y0 : Y1 - y0, X0 - x0 : X1 - x0]
        rgb = (o[:3] - self._mean) / self._std
        a = (o[3:4] / 255.0).clamp(0, 1)
        out[b, :, Y0:Y1, X0:X1] = a * rgb + (1 - a) * out[b, :, Y0:Y1, X0:X1]
        alpha[b, Y0:Y1, X0:X1] = a[0]
        return True

    def _occlude(self, x, gt=None, kw=None, cats=None):
        """x: normalised RGB batch (B,3,H,W). Returns occluded copy, alpha canvas (B,H,W) and, when an animal bank
        is used, the pasted animals' keypoints neg (B,K,3) in input coords (v=0 where none)."""
        B, _, H, W = x.shape
        out, alpha = x.clone(), torch.zeros(B, H, W, device=x.device)
        self._neg = np.zeros((B, 17, 3), np.float32)
        use_animal = bool(self.animals) and gt is not None
        if (self.occ_mode == "scene" or use_animal) and gt is not None:
            from mmpose.datasets.transforms.occluder_placement import scene_place

            Kh, Kw = gt.shape[-2:]
            idx = gt.flatten(2).argmax(-1).cpu().numpy()
            kpx = np.stack(
                [(idx % Kw + 0.5) * W / Kw, (idx // Kw + 0.5) * H / Kh], -1
            )  # (B,K,2) input coords
            vis = kw.cpu().numpy() > 0
        cls_names = list(self.occ_cls)
        for b in range(B):
            if random.random() > self.occ_prob:
                continue
            if use_animal and vis[b].sum() >= 2 and random.random() < self.animal_p:
                if self._paste_animal(out, alpha, b, kpx[b], vis[b], H, W, None if cats is None else cats[b]):
                    continue  # v2: if no acceptable animal placement, fall through to a VOC object
            if self.occ_mode == "scene" and gt is not None and vis[b].sum() >= 2:
                for _ in range(self.tries):
                    c = cls_names[random.randrange(len(cls_names))]
                    o = self.occ_cls[c][random.randrange(len(self.occ_cls[c]))]
                    pl = scene_place(
                        np.random,
                        kpx[b],
                        vis[b],
                        o.shape[1],
                        o.shape[2],
                        c,
                        H,
                        W,
                        level=random.uniform(*self.level_range),
                        hang_p=self.hang_p,
                    )
                    if pl is None:
                        continue
                    s_, x0, y0, _ = pl
                    save = out[b].clone(), alpha[b].clone()
                    if not self._paste(out, alpha, b, o, s_, x0, y0, random.random() < 0.5):
                        continue
                    pts = kpx[b][vis[b]].astype(int).clip(0, [W - 1, H - 1])
                    nh = int((alpha[b, pts[:, 1], pts[:, 0]] > 0.8).sum())
                    if 1 <= nh <= 0.6 * len(pts):
                        break
                    out[b], alpha[b] = save  # reject and retry (last try is kept below if none fits)
                else:
                    pass
                if alpha[b].max() == 0 and pl is not None:  # nothing accepted: keep last valid placement
                    self._paste(out, alpha, b, o, s_, x0, y0, False)
                continue
            o = self.occ[random.randrange(len(self.occ))]
            area = random.uniform(*self.area_range) * H * W
            s_ = (area / (o.shape[1] * o.shape[2])) ** 0.5
            oh, ow = min(H, max(2, int(o.shape[1] * s_))), min(W, max(2, int(o.shape[2] * s_)))
            self._paste(
                out,
                alpha,
                b,
                o,
                s_,
                random.randint(0, W - ow),
                random.randint(0, H - oh),
                random.random() < 0.5,
            )
        return out, alpha

    def _paste_animal(self, out, alpha, b, kp, vis, H, W, cat):
        """E16: paste one bank animal standing on the ground next to / in front of the target; record its keypoints."""
        from mmpose.datasets.transforms.occluder_placement import animal_extent

        fam = self.cat2family.get(int(cat)) if cat is not None else None
        pool = self.animals_by_family.get(fam) if (fam and random.random() < self.same_family_p) else None
        x0a, y0a, x1a, y1a, feet = animal_extent(kp, vis)
        ah = max(2.0, y1a - y0a)
        vis_idx = np.where(vis)[0]
        best = None
        for _ in range(self.tries):
            i = pool[random.randrange(len(pool))] if pool else random.randrange(len(self.animals))
            o, k, _f = self.animals[i]
            oh, ow = o.shape[1], o.shape[2]
            s_ = random.uniform(*self.animal_hfrac) * ah / oh
            if s_ > 3.0:
                continue
            cx = kp[vis_idx[random.randrange(len(vis_idx))], 0] + random.uniform(-0.3, 0.3) * max(
                2.0, x1a - x0a
            )
            y0 = int(round(feet + random.uniform(0, 0.12) * ah - oh * s_))
            x0 = int(round(cx - ow * s_ / 2))
            flip = random.random() < 0.5
            save = out[b].clone(), alpha[b].clone()
            if not self._paste(out, alpha, b, o, s_, x0, y0, flip):
                continue
            pts = kp[vis].astype(int).clip(0, [W - 1, H - 1])
            nh = int((alpha[b, pts[:, 1], pts[:, 0]] > 0.8).sum())
            best = (o, k, s_, x0, y0, flip)
            if 1 <= nh <= self.animal_max_hidden * len(pts):
                break
            out[b], alpha[b] = save
        else:
            if best is None or not self.animal_fallback:
                return False
            o, k, s_, x0, y0, flip = best
            self._paste(out, alpha, b, o, s_, x0, y0, flip)  # keep the last valid one (pilot v1 behaviour)
        o, k, s_, x0, y0, flip = best
        kk = k.copy()
        if flip:
            kk[:, 0] = o.shape[2] - 1 - kk[:, 0]
            kk = kk[self.FLIP]
        kk[:, 0] = x0 + kk[:, 0] * s_
        kk[:, 1] = y0 + kk[:, 1] * s_
        inside = (kk[:, 2] > 0) & (kk[:, 0] >= 0) & (kk[:, 0] < W) & (kk[:, 1] >= 0) & (kk[:, 1] < H)
        kk[:, 2] = inside.astype(np.float32)
        self._neg[b] = kk
        return True

    def loss(self, inputs, data_samples):
        with torch.no_grad():
            gt_ = torch.stack([d.gt_fields.heatmaps for d in data_samples])
            kw_ = torch.cat([d.gt_instance_labels.keypoint_weights for d in data_samples])
            cats = [d.metainfo.get("category_id", None) for d in data_samples] if self.animals else None
            x_occ, alpha = self._occlude(inputs, gt_, kw_, cats)
            t_in = inputs if self.teacher_input == "clean" else x_occ  # E14: teacher sees the occluded crop
            with torch.autocast("cuda", dtype=torch.float16, enabled=self.teacher_fp16):
                th = self.teacher.head
                t_hm = th.final_layer(th.conv_layers(th.deconv_layers(self.teacher.extract_feat(t_in)[-1])))
            t_hm = t_hm.float()

        sh = self.student.head
        s_hm = sh.forward(self.student.extract_feat(x_occ))
        gt = torch.stack([d.gt_fields.heatmaps for d in data_samples])
        kw = torch.cat([d.gt_instance_labels.keypoint_weights for d in data_samples])
        losses = dict(loss_kpt=sh.loss_module(s_hm, gt, kw))

        w = torch.ones_like(kw) if self.kd_all_keypoints else kw.clone()
        B, K, Hh, Wh = t_hm.shape
        sc = Hh / inputs.shape[-2]
        idx = t_hm.flatten(2).argmax(-1)
        py, px = (idx // Wh).float(), (idx % Wh).float()
        iy = ((py + 0.5) / sc).long().clamp(0, alpha.shape[1] - 1)
        ix = ((px + 0.5) / sc).long().clamp(0, alpha.shape[2] - 1)
        inside = (
            alpha[torch.arange(B, device=alpha.device)[:, None], iy, ix] > 0.5
        ).float()  # teacher peak under the object
        if self.hidden_kd_extra > 0:
            w = w * (1 + self.hidden_kd_extra * inside)
        losses["loss_kd_hm"] = self.hm_kd_weight * sh.loss_module(s_hm, t_hm, w)
        if self.neg_weight > 0 and self.animals:
            neg = torch.from_numpy(self._neg).to(s_hm.device)  # (B,K,3) input coords
            nx, ny, nv = neg[..., 0] * sc, neg[..., 1] * sc, neg[..., 2]  # heatmap coords
            gx = (gt.flatten(2).argmax(-1) % Wh).float()
            gy = (gt.flatten(2).argmax(-1) // Wh).float()
            far = ((nx - gx) ** 2 + (ny - gy) ** 2 > (3 * self.neg_sigma) ** 2) | (
                kw <= 0
            )  # skip when it coincides with the own keypoint
            valid = (nv > 0) & far
            ys = torch.arange(Hh, device=s_hm.device).view(1, 1, Hh, 1).float()
            xs = torch.arange(Wh, device=s_hm.device).view(1, 1, 1, Wh).float()
            G = (
                torch.exp(
                    -((xs - nx[..., None, None]) ** 2 + (ys - ny[..., None, None]) ** 2)
                    / (2 * self.neg_sigma**2)
                )
                * valid[..., None, None].float()
            )
            losses["loss_neg"] = self.neg_weight * (((s_hm - t_hm) ** 2) * G).mean()
            losses["neg_frac"] = valid.float().mean()
        losses["occ_hidden_frac"] = inside.mean()  # logged only (no 'loss' in the name)
        _, acc, _ = pose_pck_accuracy(output=to_numpy(s_hm), target=to_numpy(gt), mask=to_numpy(kw) > 0)
        losses["acc_pose"] = torch.tensor(acc, device=gt.device)
        return losses
