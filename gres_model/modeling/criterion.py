import torch
import torch.nn.functional as F
from torch import nn


class ReferringCriterion(nn.Module):
    def __init__(self, weight_dict, empty_class_weight):
        super().__init__()
        self.weight_dict = weight_dict
        self.empty_class_weight = empty_class_weight

    def forward(self, outputs, targets):
        targets = self.prepare_targets(targets)
        mask_bce, mask_dice = self.loss_category_masks(outputs, targets)
        aux_bce, aux_dice = self.loss_aux_masks(outputs, targets)
        no_target_loss = self.loss_no_target(outputs, targets)
        text_category_loss = self.loss_text_category(outputs, targets)

        return {
            "loss_category_bce": mask_bce,
            "loss_category_dice": mask_dice,
            "loss_aux_bce": aux_bce,
            "loss_aux_dice": aux_dice,
            "loss_no_target": no_target_loss,
            "loss_text_category": text_category_loss,
            "loss_visual_prior": self.loss_visual_prior(outputs, targets),
        }

    def prepare_targets(self, targets):
        mask_targets = torch.stack([target["masks"] for target in targets]).float()
        return {
            "masks": mask_targets,
            "present": mask_targets.flatten(2).any(dim=-1).float(),
            "no_target_labels": torch.stack([target["empty"] for target in targets]).float(),
            "text_category_labels": torch.stack([target["text_category_labels"] for target in targets]),
            "visual_prior_targets": torch.stack([target["visual_prior_targets"] for target in targets]),
        }

    def loss_visual_prior(self, outputs, targets):
        mask_targets = targets["visual_prior_targets"]
        present = mask_targets.flatten(2).any(dim=-1).float()
        bce, dice = self.loss_masks(outputs["visual_prior_logits"], mask_targets, present)
        return bce + dice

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

    def loss_category_masks(self, outputs, targets):
        final_logits = F.interpolate(
            outputs["query_masks"].float(), size=targets["masks"].shape[-2:],
            mode="bilinear", align_corners=False,
        )
        return self.loss_masks(final_logits, targets["masks"], targets["present"])

    def loss_aux_masks(self, outputs, targets):
        level_weights = (0.25, 0.5, 1.0)
        aux_bce = outputs["query_masks"].new_zeros((), dtype=torch.float32)
        aux_dice = outputs["query_masks"].new_zeros((), dtype=torch.float32)
        for weight, logits in zip(level_weights, outputs["aux_query_masks"]):
            level_targets = F.interpolate(
                targets["masks"], size=logits.shape[-2:],
                mode="bilinear", align_corners=False,
            )
            level_bce, level_dice = self.loss_masks(logits, level_targets, targets["present"])
            aux_bce = aux_bce + weight * level_bce
            aux_dice = aux_dice + weight * level_dice
        return aux_bce / sum(level_weights), aux_dice / sum(level_weights)

    def loss_no_target(self, outputs, targets):
        return F.binary_cross_entropy_with_logits(
            outputs["no_target_logits"].float(), targets["no_target_labels"],
        )

    def loss_text_category(self, outputs, targets):
        text_category_loss = F.binary_cross_entropy_with_logits(
            outputs["text_category_logits"].float(), targets["text_category_labels"],
            reduction="none",
        ).mean(dim=-1)
        text_category_valid = 1.0 - targets["no_target_labels"]
        return (
            (text_category_loss * text_category_valid).sum()
            / text_category_valid.sum().clamp(min=1.0)
        )
