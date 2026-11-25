import torch
import torch.nn.functional as F
from torch import nn


def mask_bce_loss(logits, targets):
    logits = logits.float().flatten(2)
    targets = targets.flatten(2)
    return F.binary_cross_entropy_with_logits(logits, targets, reduction="none").mean(dim=-1)


def dice_loss(logits, targets):
    logits = logits.float().flatten(2)
    targets = targets.flatten(2)
    probabilities = logits.sigmoid()
    numerator = 2.0 * (probabilities * targets).sum(dim=-1)
    denominator = probabilities.sum(dim=-1) + targets.sum(dim=-1)
    return 1.0 - (numerator + 1.0) / (denominator + 1.0)


class ReferringCriterion(nn.Module):
    def __init__(self, weight_dict, vis_on):
        super().__init__()
        self.weight_dict = weight_dict
        self.vis_on = vis_on

    def forward(self, outputs, targets):
        targets = self.prepare_targets(targets)
        mask_bce, mask_dice = self.loss_category_masks(outputs, targets)
        aux_bce, aux_dice = self.loss_aux_masks(outputs, targets)
        category_existence_loss = self.loss_category_existence(outputs, targets)
        target_loss = self.loss_target(outputs, targets)
        text_category_loss = self.loss_text_category(outputs, targets)
        losses = {
            "loss_category_bce": mask_bce,
            "loss_category_dice": mask_dice,

            "loss_aux_bce": aux_bce,
            "loss_aux_dice": aux_dice,

            "loss_category_existence": category_existence_loss,
            "loss_target": target_loss,
            "loss_text_category": text_category_loss,
        }
        if self.vis_on:
            spatial_bce, spatial_dice = self.loss_category_spatial(outputs, targets)
            losses["loss_category_spatial_bce"] = spatial_bce
            losses["loss_category_spatial_dice"] = spatial_dice
        return losses

    def prepare_targets(self, targets):
        mask_targets = torch.stack([target["masks"] for target in targets]).float()
        prepared = {
            "masks": mask_targets,
            "present": mask_targets.flatten(2).any(dim=-1).float(),
            "target_labels": 1.0 - torch.stack(
                [target["empty"] for target in targets]
            ).float(),
            "text_category_labels": torch.stack([target["text_category_labels"] for target in targets]),
            "text_category_valid": torch.stack(
                [target["text_category_valid"] for target in targets]
            ).float(),
        }
        if self.vis_on:
            prepared["category_spatial_masks"] = torch.stack(
                [target["category_spatial_masks"] for target in targets]
            ).float()
        return prepared

    def loss_present_masks(self, logits, mask_targets, present):
        present_count = present.sum(dim=-1).clamp(min=1.0)
        valid = present.any(dim=-1).float()
        valid_count = valid.sum().clamp(min=1.0)

        bce = mask_bce_loss(logits, mask_targets)
        bce = (((bce * present).sum(dim=-1) / present_count) * valid).sum() / valid_count

        dice = dice_loss(logits, mask_targets)
        dice = (((dice * present).sum(dim=-1) / present_count) * valid).sum() / valid_count
        
        return bce, dice

    def loss_spatial_masks(self, logits, mask_targets, present):
        absent = 1.0 - present
        present_count = present.sum(dim=-1).clamp(min=1.0)
        absent_count = absent.sum(dim=-1).clamp(min=1.0)

        bce = mask_bce_loss(logits, mask_targets)
        bce = ( (bce * present).sum(dim=-1) / present_count + (bce * absent).sum(dim=-1) / absent_count ).mean()

        dice = dice_loss(logits, mask_targets)
        dice = ((dice * present).sum(dim=-1) / present_count).mean()
        return bce, dice

    def loss_category_masks(self, outputs, targets):
        final_logits = F.interpolate(
            outputs["query_masks"].float(), size=targets["masks"].shape[-2:],
            mode="bilinear", align_corners=False,
        )
        return self.loss_present_masks(final_logits, targets["masks"], targets["present"])

    def loss_aux_masks(self, outputs, targets):
        aux_bce = outputs["query_masks"].new_zeros((), dtype=torch.float32)
        aux_dice = outputs["query_masks"].new_zeros((), dtype=torch.float32)
        for logits in outputs["aux_query_masks"]:
            level_targets = F.interpolate(
                targets["masks"], size=logits.shape[-2:],
                mode="bilinear", align_corners=False,
            )
            level_bce, level_dice = self.loss_present_masks(logits, level_targets, targets["present"])
            aux_bce = aux_bce + level_bce
            aux_dice = aux_dice + level_dice
        return aux_bce, aux_dice

    def loss_category_spatial(self, outputs, targets):
        logits = outputs["category_spatial_logits"].float()
        mask_targets = F.adaptive_max_pool2d(
            targets["category_spatial_masks"], logits.shape[-2:]
        )
        present = mask_targets.flatten(2).any(dim=-1).float()
        return self.loss_spatial_masks(logits, mask_targets, present)

    def loss_category_existence(self, outputs, targets):
        logits = outputs["category_existence_logits"].float()
        labels = targets["present"]
        loss = F.binary_cross_entropy_with_logits(logits, labels, reduction="none")
        positive = labels
        negative = 1.0 - labels
        positive_loss = (loss * positive).sum(dim=-1) / positive.sum(dim=-1).clamp(min=1.0)
        negative_loss = (loss * negative).sum(dim=-1) / negative.sum(dim=-1).clamp(min=1.0)
        return (positive_loss + negative_loss).mean()

    def loss_target(self, outputs, targets):
        return F.binary_cross_entropy_with_logits(
            outputs["target_logits"].float(), targets["target_labels"]
        )

    def loss_text_category(self, outputs, targets):
        text_category_loss = F.binary_cross_entropy_with_logits(
            outputs["text_category_logits"].float(), targets["text_category_labels"],
            reduction="none",
        ).mean(dim=-1)
        text_category_valid = targets["text_category_valid"]
        return (
            (text_category_loss * text_category_valid).sum()
            / text_category_valid.sum().clamp(min=1.0)
        )
