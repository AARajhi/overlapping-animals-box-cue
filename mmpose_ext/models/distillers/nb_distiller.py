# Local addition. Not part of MMPose 1.3.2.
# Occlusion-aware distillation (exact E11b recipe, OcclusionAwareDistiller) for a student with a 4th input channel (neighbour-box map).
# inputs = 4 channels (RGB normalised + neighbour map). The VOC object is pasted into the RGB channels only; the teacher sees the clean
# RGB crop (3 channels, as before); the student sees the occluded RGB crop + the neighbour map.
import torch

from mmpose.evaluation.functional import pose_pck_accuracy
from mmpose.registry import MODELS
from mmpose.utils.tensor_utils import to_numpy

from .occlusion_distiller import OcclusionAwareDistiller


@MODELS.register_module()
class NBOcclusionDistiller(OcclusionAwareDistiller):

    def loss(self, inputs, data_samples):
        rgb, nb = inputs[:, :3].contiguous(), inputs[:, 3:]
        with torch.no_grad():
            gt_ = torch.stack([d.gt_fields.heatmaps for d in data_samples])
            kw_ = torch.cat([d.gt_instance_labels.keypoint_weights for d in data_samples])
            x_occ, alpha = self._occlude(rgb, gt_, kw_, None)
            t_in = rgb if self.teacher_input == "clean" else x_occ
            with torch.autocast("cuda", dtype=torch.float16, enabled=self.teacher_fp16):
                th = self.teacher.head
                t_hm = th.final_layer(th.conv_layers(th.deconv_layers(self.teacher.extract_feat(t_in)[-1])))
            t_hm = t_hm.float()
        sh = self.student.head
        s_hm = sh.forward(self.student.extract_feat(torch.cat([x_occ, nb], 1)))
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
        inside = (alpha[torch.arange(B, device=alpha.device)[:, None], iy, ix] > 0.5).float()
        if self.hidden_kd_extra > 0:
            w = w * (1 + self.hidden_kd_extra * inside)
        losses["loss_kd_hm"] = self.hm_kd_weight * sh.loss_module(s_hm, t_hm, w)
        losses["occ_hidden_frac"] = inside.mean()
        losses["nb_frac"] = (
            (nb.flatten(1).max(1)[0] > 0).float().mean()
        )  # share of crops with a neighbour in the map (logged)
        _, acc, _ = pose_pck_accuracy(output=to_numpy(s_hm), target=to_numpy(gt), mask=to_numpy(kw) > 0)
        losses["acc_pose"] = torch.tensor(acc, device=gt.device)
        return losses
