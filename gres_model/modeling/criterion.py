import torch
import torch.nn.functional as F
from torch import nn


def sigmoid_bce_loss(
        inputs: torch.Tensor,
        targets: torch.Tensor):
    """Sigmoid BCE loss between mask logits and binary targets.

    Args:
        inputs:  [N, H*W] predicted logits.
        targets: [N, H*W] binary ground truth.
    Returns:
        scalar loss (mean over all elements).
    """
    return F.binary_cross_entropy_with_logits(inputs.float(), targets.float(), reduction="mean")


def dice_loss(
        inputs: torch.Tensor,
        targets: torch.Tensor):
    """Dice loss between mask logits (after sigmoid) and binary targets.

    Args:
        inputs:  [N, H*W] predicted logits.
        targets: [N, H*W] binary ground truth.
    Returns:
        scalar loss (mean over N).
    """
    inputs = inputs.float().sigmoid()
    targets = targets.float()
    numerator = 2 * (inputs * targets).sum(dim=-1)
    denominator = inputs.sum(dim=-1) + targets.sum(dim=-1)
    loss = 1 - (numerator + 1) / (denominator + 1)
    return loss.mean()


class ReferringCriterion(nn.Module):
    def __init__(self, weight_dict, losses, matcher=None):
        super().__init__()
        self.weight_dict = weight_dict
        self.losses = losses
        self.matcher = matcher

    def get_loss(self, loss, outputs, targets):
        assert loss == "masks", f"do you really want to compute {loss} loss?"
        query_masks = outputs["query_masks"]
        gt_masks_list = [t["masks"] for t in targets]
        indices = self.matcher(query_masks, gt_masks_list)
        return self.loss_instance_masks(outputs, targets, indices)

    def loss_instance_masks(self, outputs, targets, indices):
        """Instance-level mask loss with Hungarian matching.

        Only matched queries are supervised. Unmatched queries are left
        unconstrained by the mask loss and handled by the gate loss.
        """
        query_masks = outputs["query_masks"]   # [B, Q, H, W]
        bs, _, h, w = query_masks.shape

        gt_masks_list = [t["masks"] for t in targets]  # List[[N_i, H_gt, W_gt]]

        matched_bce = torch.tensor(0.0, device=query_masks.device)
        matched_dice = torch.tensor(0.0, device=query_masks.device)
        num_matched_samples = 0

        for b in range(bs):
            pred_all = query_masks[b]  # [Q, H, W]
            matched_pred_idx, matched_gt_idx = indices[b]

            # --- Matched pairs ---
            if len(matched_pred_idx) > 0:
                gt = gt_masks_list[b]
                gt_resized = F.interpolate(
                    gt.unsqueeze(1).float(), size=(h, w),
                    mode="bilinear", align_corners=False,
                ).squeeze(1)
                matched_pred = pred_all[matched_pred_idx].flatten(1)
                matched_gt = gt_resized[matched_gt_idx].flatten(1)
                num_matched = matched_pred.shape[0]
                matched_bce = matched_bce + sigmoid_bce_loss(matched_pred, matched_gt) * num_matched
                matched_dice = matched_dice + dice_loss(matched_pred, matched_gt) * num_matched
                num_matched_samples += num_matched

        if num_matched_samples > 0:
            matched_bce = matched_bce / num_matched_samples
            matched_dice = matched_dice / num_matched_samples

        return {
            "loss_inst_matched_bce": matched_bce,
            "loss_inst_matched_dice": matched_dice,
        }
    
    def loss_query_gate(self, outputs, targets, indices):
        """Assignment-aware query gate loss.

        Hungarian matched queries are positives.  All other queries are
        negatives; empty samples naturally have no matched queries, so all
        gates are pushed to zero. Positive and negative gates are balanced
        when both are present in the batch.
        """
        query_gate_logits = outputs["query_gate_logits"]  # [B, Q]
        gate_targets = torch.zeros_like(query_gate_logits)

        for b, (matched_pred_idx, _) in enumerate(indices):
            if len(matched_pred_idx) > 0:
                gate_targets[b, matched_pred_idx] = 1.0

        loss_per_query = F.binary_cross_entropy_with_logits(
            query_gate_logits,
            gate_targets,
            reduction="none",
        )

        pos = gate_targets > 0.5
        neg = ~pos
        if pos.any() and neg.any():
            loss_gate = 0.5 * loss_per_query[pos].mean() + 0.5 * loss_per_query[neg].mean()
        elif pos.any():
            loss_gate = loss_per_query[pos].mean()
        else:
            loss_gate = loss_per_query[neg].mean()

        return {
            "loss_query_gate": loss_gate,
        }

    def _resize_union_mask(self, masks, size, device):
        if masks.shape[0] == 0:
            return torch.zeros(size, dtype=torch.bool, device=device)

        resized = F.interpolate(
            masks.to(device).unsqueeze(1).float(),
            size=size,
            mode="bilinear",
            align_corners=False,
        ).squeeze(1)
        return resized.max(dim=0).values > 0.5

    def loss_refute(self, outputs, targets):
        """Pixel-level refutation loss: candidate pixels are negative evidence."""
        refute_logit = outputs["refute_logit"]  # [B, 1, H, W]
        bs, _, h, w = refute_logit.shape

        refute_targets = []
        for b in range(bs):
            target = targets[b]
            target_union = self._resize_union_mask(target["masks"], (h, w), refute_logit.device)
            candidate_masks = target.get("candidate_masks", target["masks"][:0])
            candidate_union = self._resize_union_mask(candidate_masks, (h, w), refute_logit.device)
            refute_targets.append((candidate_union & ~target_union).float())

        refute_target = torch.stack(refute_targets, dim=0).unsqueeze(1)

        return {
            "loss_refute_bce": sigmoid_bce_loss(refute_logit.flatten(1), refute_target.flatten(1)),
            "loss_refute_dice": dice_loss(refute_logit.flatten(1), refute_target.flatten(1)),
        }

    def forward(self, outputs, targets):
        # Compute Hungarian matching once, then reuse the same assignment in
        # all query-level losses that need it.
        query_masks = outputs["query_masks"]
        gt_masks_list = [t["masks"] for t in targets]
        indices = self.matcher(query_masks, gt_masks_list, outputs.get("query_gate_logits"))

        losses = {}
        losses.update(self.loss_instance_masks(outputs, targets, indices))
        losses.update(self.loss_query_gate(outputs, targets, indices))
        losses.update(self.loss_refute(outputs, targets))

        return losses
