# Local addition. Not part of MMPose 1.3.2.
# Occlusion-aware distillation (exact E11b recipe: VOC object pasted on the student's crop, teacher sees the clean crop, x2 weight
# for keypoints whose teacher peak lies under the object) for an RTMPose student with a SimCC head (1-D x / y classification),
# optionally with the 4th neighbour-box channel (inputs with 4 channels: the object is pasted into RGB only; the teacher sees RGB).
# Teacher target: the ViTPose-B heatmap (64 x 64) -> per keypoint its max-projection on x and on y (a Gaussian of the same width as
# the heatmap blob), upsampled linearly to the SimCC bins (512 = 256 px x 2) and divided by its maximum (peak 1, like the
# SimCCLabel targets with normalize=False). The heatmap blob (sigma 2 heatmap px = 16 bins) is wider than the SimCC label
# (sigma 5.66 bins), so the projection is raised to the power kd_power = (16 / 5.66)^2 ~ 8, which narrows a Gaussian by
# sqrt(kd_power) without moving its peak. Loss: the student's own KLDiscretLoss (label softmax, beta 10) against the teacher target.
#   loss = KL(student, GT, visible kpts) + kd_weight * KL(student, teacher, all kpts, weight 1 + hidden_kd_extra if hidden)
import torch
import torch.nn.functional as F

from mmpose.registry import MODELS

from .occlusion_distiller import OcclusionAwareDistiller


@MODELS.register_module()
class SimCCOcclusionDistiller(OcclusionAwareDistiller):

    def __init__(self, *args, kd_power=8.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.kd_power = kd_power

    def _teacher_simcc(self, t_hm, nx, ny):
        px = t_hm.clamp(min=0).amax(2)  # (B,K,Wh) max over y
        py = t_hm.clamp(min=0).amax(3)  # (B,K,Hh) max over x
        B, K, _ = px.shape
        px = F.interpolate(px.reshape(B * K, 1, -1), size=nx, mode="linear", align_corners=False).reshape(
            B, K, nx
        )
        py = F.interpolate(py.reshape(B * K, 1, -1), size=ny, mode="linear", align_corners=False).reshape(
            B, K, ny
        )
        px = (px / px.amax(-1, keepdim=True).clamp(min=1e-6)) ** self.kd_power
        py = (py / py.amax(-1, keepdim=True).clamp(min=1e-6)) ** self.kd_power
        return px, py

    def loss(self, inputs, data_samples):
        rgb = inputs[:, :3].contiguous()
        nb = inputs[:, 3:] if inputs.shape[1] > 3 else None
        with torch.no_grad():
            kw_ = torch.cat([d.gt_instance_labels.keypoint_weights for d in data_samples])
            x_occ, alpha = self._occlude(rgb, None, kw_, None)
            t_in = rgb if self.teacher_input == "clean" else x_occ
            with torch.autocast("cuda", dtype=torch.float16, enabled=self.teacher_fp16):
                th = self.teacher.head
                t_hm = th.final_layer(th.conv_layers(th.deconv_layers(self.teacher.extract_feat(t_in)[-1])))
            t_hm = t_hm.float()
        sh = self.student.head
        s_in = x_occ if nb is None else torch.cat([x_occ, nb], 1)
        pred_x, pred_y = sh.forward(self.student.extract_feat(s_in))
        gt_x = torch.cat([d.gt_instance_labels.keypoint_x_labels for d in data_samples], dim=0)
        gt_y = torch.cat([d.gt_instance_labels.keypoint_y_labels for d in data_samples], dim=0)
        kw = torch.cat([d.gt_instance_labels.keypoint_weights for d in data_samples], dim=0)
        losses = dict(loss_kpt=sh.loss_module((pred_x, pred_y), (gt_x, gt_y), kw))
        tx, ty = self._teacher_simcc(t_hm, pred_x.shape[-1], pred_y.shape[-1])
        B, K, Hh, Wh = t_hm.shape
        sc = Hh / inputs.shape[-2]
        idx = t_hm.flatten(2).argmax(-1)
        iy = (((idx // Wh).float() + 0.5) / sc).long().clamp(0, alpha.shape[1] - 1)
        ix = (((idx % Wh).float() + 0.5) / sc).long().clamp(0, alpha.shape[2] - 1)
        inside = (alpha[torch.arange(B, device=alpha.device)[:, None], iy, ix] > 0.5).float()
        w = torch.ones_like(kw) if self.kd_all_keypoints else kw.clone()
        if self.hidden_kd_extra > 0:
            w = w * (1 + self.hidden_kd_extra * inside)
        losses["loss_kd_simcc"] = self.hm_kd_weight * sh.loss_module((pred_x, pred_y), (tx, ty), w)
        losses["occ_hidden_frac"] = inside.mean()
        if nb is not None:
            losses["nb_frac"] = (nb.flatten(1).max(1)[0] > nb.flatten(1).min(1)[0]).float().mean()
        losses["acc_kd_peak"] = (
            ((tx.argmax(-1) - gt_x.argmax(-1)).abs() <= 8).float()[kw > 0].mean()
        )  # teacher target vs GT peak (logged)
        return losses
