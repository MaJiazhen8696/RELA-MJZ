import torch
import torch.nn.functional as F
from torch import nn


def sigmoid_bce_loss(
        inputs: torch.Tensor,
        targets: torch.Tensor,
        weights: torch.Tensor = None):
    """Sigmoid BCE loss between mask logits and binary targets.

    Args:
        inputs:  [..., N, H*W] predicted logits.
        targets: [..., N, H*W] binary ground truth.
        weights: [..., N] optional per-mask weight.
    Returns:
        scalar loss.
    """
    loss = F.binary_cross_entropy_with_logits(
        inputs.float(), targets.float(), reduction="none").mean(dim=-1)
    if weights is None:
        return loss.mean()
    return (loss * weights).sum() / weights.sum().clamp(min=1.0)


def dice_loss(
        inputs: torch.Tensor,
        targets: torch.Tensor,
        weights: torch.Tensor = None):
    """Dice loss between mask logits (after sigmoid) and binary targets.

    Args:
        inputs:  [..., N, H*W] predicted logits.
        targets: [..., N, H*W] binary ground truth.
        weights: [..., N] optional per-mask weight.
    Returns:
        scalar loss.
    """
    inputs = inputs.float().sigmoid()
    targets = targets.float()
    numerator = 2 * (inputs * targets).sum(dim=-1)
    denominator = inputs.sum(dim=-1) + targets.sum(dim=-1)
    loss = 1 - (numerator + 1) / (denominator + 1)
    if weights is None:
        return loss.mean()
    return (loss * weights).sum() / weights.sum().clamp(min=1.0)


class ReferringCriterion(nn.Module):
    def __init__(self, weight_dict, matcher=None):
        super().__init__()
        self.weight_dict = weight_dict
        self.matcher = matcher

    def loss_instance_masks(self, outputs, targets, indices):
        query_masks = outputs["query_masks"][:, 1:]
        bs, num_referent, h, w = query_masks.shape
        mask_targets = torch.zeros_like(query_masks, dtype=torch.float32)
        mask_weights = query_masks.new_full((bs, num_referent), 0.1, dtype=torch.float32)

        for b, (matched_pred_idx, matched_gt_idx) in enumerate(indices):
            if len(matched_pred_idx) == 0:
                continue
            gt_resized = F.interpolate(
                targets[b]["masks"].unsqueeze(1).float(), size=(h, w),
                mode="bilinear", align_corners=False,
            ).squeeze(1)
            referent_idx = matched_pred_idx - 1
            mask_targets[b, referent_idx] = gt_resized[matched_gt_idx]
            mask_weights[b, referent_idx] = 1.0

        query_masks = query_masks.flatten(2)
        mask_targets = mask_targets.flatten(2)

        return {
            "loss_inst_bce": sigmoid_bce_loss(query_masks, mask_targets, mask_weights),
            "loss_inst_dice": dice_loss(query_masks, mask_targets, mask_weights),
        }
    
    def loss_aux_masks(self, outputs, targets, indices):
        level_weights = [0.25, 0.5, 1.0]
        device = outputs["query_masks"].device
        total_bce = torch.tensor(0.0, device=device)
        total_dice = torch.tensor(0.0, device=device)

        for level_weight, aux_masks in zip(level_weights, outputs["aux_query_masks"]):
            pred = aux_masks[:, 1:]
            bs, num_referent, h, w = pred.shape
            mask_targets = torch.zeros_like(pred, dtype=torch.float32)
            mask_weights = pred.new_full((bs, num_referent), 0.1, dtype=torch.float32)

            for b, (matched_pred_idx, matched_gt_idx) in enumerate(indices):
                if len(matched_pred_idx) == 0:
                    continue
                gt_small = F.adaptive_max_pool2d(
                    targets[b]["masks"].unsqueeze(1).float(), (h, w)).squeeze(1)
                referent_idx = matched_pred_idx - 1
                mask_targets[b, referent_idx] = gt_small[matched_gt_idx]
                mask_weights[b, referent_idx] = 1.0

            pred = pred.flatten(2)
            mask_targets = mask_targets.flatten(2)
            total_bce = total_bce + level_weight * sigmoid_bce_loss(pred, mask_targets, mask_weights)
            total_dice = total_dice + level_weight * dice_loss(pred, mask_targets, mask_weights)

        norm = sum(level_weights)
        return {
            "loss_aux_bce": total_bce / norm,
            "loss_aux_dice": total_dice / norm,
        }

    def loss_region_relevance(self, outputs, targets, indices):
        relevance_logits = outputs["region_relevance_logits"]
        relevance_targets = torch.zeros_like(relevance_logits)
        relevance_weights = relevance_logits.new_full(relevance_logits.shape, 0.1)

        for b, (matched_pred_idx, _) in enumerate(indices):
            if len(matched_pred_idx) > 0:
                region_idx = matched_pred_idx - 1
                relevance_targets[b, region_idx] = 1.0
                relevance_weights[b, region_idx] = 1.0

        relevance_weights = relevance_weights * outputs["pooled_mask_valid"].to(
            relevance_weights.dtype
        )
        loss_relevance = F.binary_cross_entropy_with_logits(
            relevance_logits,
            relevance_targets,
            reduction="none",
        )
        loss_relevance = (
            loss_relevance * relevance_weights
        ).sum() / relevance_weights.sum().clamp(min=1.0)

        return {
            "loss_region_relevance": loss_relevance,
        }

    def loss_annotated_region_relevance(self, outputs):
        return {
            "loss_annotated_region_relevance": F.binary_cross_entropy_with_logits(
                outputs["annotated_region_relevance_logits"],
                outputs["annotated_region_relevance_targets"],
            ),
        }

    def build_assign_target(self, gt_masks, index_pair, size):
        target = torch.zeros(size, dtype=torch.long, device=gt_masks.device)

        if gt_masks.shape[0] == 0:
            return target

        gt_small = F.adaptive_max_pool2d(
            gt_masks.unsqueeze(1).float(), size).squeeze(1) > 0.5

        target[gt_small.any(0)] = -1

        matched_pred_idx, matched_gt_idx = index_pair
        matched = gt_small[matched_gt_idx].float()
        areas = matched.flatten(1).sum(-1).clamp(min=1.0)
        best = (matched / areas[:, None, None]).argmax(0)
        has = matched.any(0)
        target[has] = matched_pred_idx.to(target.device)[best[has]]

        return target

    def loss_assign(self, outputs, targets, indices):
        assign_list = outputs["query_assign"]
        total = torch.tensor(0.0, device=assign_list[0].device)

        for assign in assign_list:
            bs, _, h, w = assign.shape

            for b in range(bs):
                target = self.build_assign_target(targets[b]["masks"], indices[b], (h, w))
                logits = assign[b].flatten(1).transpose(0, 1).float()
                flat_target = target.flatten()

                ce = F.cross_entropy(
                    logits, flat_target, reduction="none", ignore_index=-1)
                fg = flat_target > 0
                bg = flat_target == 0

                if fg.any():
                    total = total + ce[fg].mean() / bs
                if bg.any():
                    total = total + ce[bg].mean() / bs

        return {"loss_assign": total / len(assign_list)}

    def forward(self, outputs, targets):
        # Compute Hungarian matching once, then reuse the same assignment in
        # all query-level losses that need it.
        query_masks = outputs["query_masks"]
        gt_masks_list = [t["masks"] for t in targets]
        indices = self.matcher(query_masks, gt_masks_list)

        losses = {}
        losses.update(self.loss_instance_masks(outputs, targets, indices))
        losses.update(self.loss_aux_masks(outputs, targets, indices))
        losses.update(self.loss_region_relevance(outputs, targets, indices))
        losses.update(self.loss_annotated_region_relevance(outputs))
        losses.update(self.loss_assign(outputs, targets, indices))

        return losses
