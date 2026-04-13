import logging

import torch
import torch.nn.functional as F
from torch import nn

from ..utils.misc import nested_tensor_from_tensor_list


def refer_ce_loss(
        inputs: torch.Tensor,
        targets: torch.Tensor,
        weight: torch.Tensor):

    loss = F.cross_entropy(inputs, targets, weight=weight)

    return loss


refer_ce_loss_jit = torch.jit.script(
    refer_ce_loss
)  # type: torch.jit.ScriptModule

class ReferringCriterion(nn.Module):
    def __init__(self, weight_dict, losses):
        super().__init__()
        self.weight_dict = weight_dict
        self.losses = losses

    def _single_channel_mask_to_logits(self, mask_logits):
        return torch.cat([torch.zeros_like(mask_logits), mask_logits], dim=1)

    def _masked_ce_loss(self, inputs, targets, class_weight, sample_mask):
        loss = F.cross_entropy(inputs, targets, weight=class_weight, reduction="none")
        sample_mask = sample_mask.to(loss.dtype).view(-1, 1, 1)
        loss = loss * sample_mask
        normalizer = sample_mask.sum() * loss.shape[-2] * loss.shape[-1]
        return loss.sum() / normalizer.clamp_min(1.0)

    def get_loss(self, loss, outputs, targets):
        loss_map = {
            'masks': self.loss_masks_refer,
        }
        assert loss in loss_map, f"do you really want to compute {loss} loss?"
        return loss_map[loss](outputs, targets)

    def loss_masks_refer(self, outputs, targets):
        src_masks = outputs["pred_masks"]
        src_minimap = outputs["pred_logits"].permute(0,2,1)
        src_nt_label = outputs["nt_label"]
        # refer_fused_mask = outputs.get("refer_fused_mask")

        masks = [t["gt_mask_merged"] for t in targets]
        target_masks, valid = nested_tensor_from_tensor_list(masks).decompose()
        target_masks = target_masks.to(src_masks)

        target_nts = torch.stack([t["empty"] for t in targets])
        # non_empty_mask = ~target_nts.bool()

        h, w = target_masks.shape[-2:]
        src_masks = F.interpolate(src_masks, (h, w), mode='bilinear', align_corners=False)
        target_mask_labels = target_masks.squeeze(1).long()

        target_minimap = F.interpolate(target_masks, (10, 10), mode='bilinear', align_corners=False).flatten(start_dim=1)

        weight = torch.FloatTensor([0.9, 1.1]).to(src_masks)

        loss_mask = \
            refer_ce_loss_jit(src_masks, target_mask_labels, weight) + \
            refer_ce_loss_jit(src_minimap, target_minimap.squeeze(1).long(), weight) * 0.1 + \
            refer_ce_loss_jit(src_nt_label, target_nts, weight) * 0.1

        losses = {
            "loss_mask": loss_mask,
        }
        # if refer_fused_mask is not None:
        #     refer_fused_mask = F.interpolate(refer_fused_mask, (h, w), mode='bilinear', align_corners=False)
        #     refer_fused_mask = self._single_channel_mask_to_logits(refer_fused_mask)
        #     losses["loss_refer_mask"] = self._masked_ce_loss(
        #         refer_fused_mask,
        #         target_mask_labels,
        #         weight,
        #         non_empty_mask,
        #     )

        del src_masks
        del target_masks
        return losses

    def forward(self, outputs, targets):
        # Compute all the requested losses
        losses = {}
        losses.update(self.loss_masks_refer(outputs, targets))

        return losses
