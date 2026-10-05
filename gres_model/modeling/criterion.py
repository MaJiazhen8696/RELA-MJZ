import torch
import torch.nn.functional as F
from torch import nn


class ReferringCriterion(nn.Module):
    def __init__(self, weight_dict, empty_class_weight):
        super().__init__()
        self.weight_dict = weight_dict
        self.empty_class_weight = empty_class_weight

    def loss_masks(self, logits, mask_targets, present):
        mask_targets = mask_targets.flatten(2)
        logits = logits.float().flatten(2)
        absent = 1.0 - present
        present_count = present.sum(dim=-1).clamp(min=1.0)
        absent_count = absent.sum(dim=-1).clamp(min=1.0)

        bce = F.binary_cross_entropy_with_logits(logits, mask_targets, reduction="none").mean(dim=-1)
        bce = (
            (bce * present).sum(dim=-1) / present_count
            + self.empty_class_weight * (bce * absent).sum(dim=-1) / absent_count
        ).mean()

        probabilities = logits.sigmoid()
        numerator = 2.0 * (probabilities * mask_targets).sum(dim=-1)
        denominator = probabilities.sum(dim=-1) + mask_targets.sum(dim=-1)
        dice = 1.0 - (numerator + 1.0) / (denominator + 1.0)
        dice = ((dice * present).sum(dim=-1) / present_count).mean()
        return bce, dice

    def forward(self, outputs, targets):
        mask_targets = torch.stack([target["masks"] for target in targets]).float()
        present = mask_targets.flatten(2).any(dim=-1).float()
        final_logits = F.interpolate(
            outputs["query_masks"].float(), size=mask_targets.shape[-2:],
            mode="bilinear", align_corners=False,
        )
        bce, dice = self.loss_masks(final_logits, mask_targets, present)
        level_weights = (0.25, 0.5, 1.0)
        aux_bce = outputs["query_masks"].new_zeros((), dtype=torch.float32)
        aux_dice = outputs["query_masks"].new_zeros((), dtype=torch.float32)
        for weight, logits in zip(level_weights, outputs["aux_query_masks"]):
            level_targets = F.interpolate(
                mask_targets, size=logits.shape[-2:],
                mode="bilinear", align_corners=False,
            )
            level_bce, level_dice = self.loss_masks(logits, level_targets, present)
            aux_bce = aux_bce + weight * level_bce
            aux_dice = aux_dice + weight * level_dice

        no_target_labels = torch.stack([target["empty"] for target in targets]).float()
        no_target_loss = F.binary_cross_entropy_with_logits(
            outputs["no_target_logits"].float(), no_target_labels,
        )
        return {
            "loss_category_bce": bce,
            "loss_category_dice": dice,
            "loss_aux_bce": aux_bce / sum(level_weights),
            "loss_aux_dice": aux_dice / sum(level_weights),
            "loss_no_target": no_target_loss,
        }
