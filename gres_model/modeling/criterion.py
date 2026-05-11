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
    return F.binary_cross_entropy_with_logits(inputs, targets, reduction="mean")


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
    inputs = inputs.sigmoid()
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
        loss_map = {
            'masks': self.loss_masks_refer,
        }
        assert loss in loss_map, f"do you really want to compute {loss} loss?"
        return loss_map[loss](outputs, targets)

    def loss_masks_refer(self, outputs, targets):
        src_masks = outputs["final_masks"]
        src_minimap = outputs["pred_logits"].permute(0,2,1)
        src_nt_label = outputs["nt_label"]

        masks = [t["gt_mask_merged"] for t in targets]
        target_masks, valid = nested_tensor_from_tensor_list(masks).decompose()
        target_masks = target_masks.to(src_masks)

        target_nts = torch.stack([t["empty"] for t in targets])

        h, w = target_masks.shape[-2:]
        src_masks = F.interpolate(src_masks, (h, w), mode='bilinear', align_corners=False)

        target_minimap = F.interpolate(target_masks, (10, 10), mode='bilinear', align_corners=False).flatten(start_dim=1)

        weight = torch.FloatTensor([0.9, 1.1]).to(src_masks)

        loss_mask = \
            refer_ce_loss_jit(src_masks, target_masks.squeeze(1).long(), weight) + \
            refer_ce_loss_jit(src_minimap, target_minimap.squeeze(1).long(), weight) * 0.1 + \
            refer_ce_loss_jit(src_nt_label, target_nts, weight) * 0.1

        losses = {
            "loss_mask": loss_mask,
        }

        del src_masks
        del target_masks
        return losses

    def loss_instance_masks(self, outputs, targets, indices):
        """Instance-level mask loss with Hungarian matching.

        For each sample in the batch:
        - If no-target (empty=True): all query masks are penalised towards 0
          (no-target loss).
        - Otherwise: matched query-GT pairs receive BCE + Dice loss,
          unmatched queries receive background loss (target = all zeros).

        Args:
            outputs: decoder output dict, must contain ``query_masks``.
            targets: list of target dicts, each with ``masks`` and ``empty``.

        Returns:
            dict with ``loss_instance`` key.
        """
        query_masks = outputs["query_masks"]   # [B, Q, H, W]
        bs, num_queries, h, w = query_masks.shape

        gt_masks_list = [t["masks"] for t in targets]  # List[[N_i, H_gt, W_gt]]

        total_bce = torch.tensor(0.0, device=query_masks.device)
        total_dice = torch.tensor(0.0, device=query_masks.device)
        num_valid_samples = 0

        for b in range(bs):
            is_empty = targets[b]["empty"]
            pred_all = query_masks[b]  # [Q, H, W]

            if is_empty:
                # --- No-target loss: all queries should predict empty ---
                pred_flat = pred_all.flatten(1)  # [Q, hw]
                tgt_flat = torch.zeros_like(pred_flat)
                total_bce = total_bce + sigmoid_bce_loss(pred_flat, tgt_flat)
                total_dice = total_dice + dice_loss(pred_flat, tgt_flat)
                num_valid_samples += 1
                continue

            matched_pred_idx, matched_gt_idx = indices[b]
            gt = gt_masks_list[b]  # [N_i, H_gt, W_gt]

            if gt.shape[0] == 0:
                # Edge case: not marked empty but no GT masks
                continue

            # Resize GT to prediction resolution
            gt_resized = F.interpolate(
                gt.unsqueeze(1).float(), size=(h, w),
                mode="bilinear", align_corners=False,
            ).squeeze(1)  # [N_i, h, w]

            # --- Matched pairs: BCE + Dice ---
            if len(matched_pred_idx) > 0:
                matched_pred = pred_all[matched_pred_idx].flatten(1)     # [M, hw]
                matched_gt = gt_resized[matched_gt_idx].flatten(1)       # [M, hw]
                total_bce = total_bce + sigmoid_bce_loss(matched_pred, matched_gt)
                total_dice = total_dice + dice_loss(matched_pred, matched_gt)

            # --- Unmatched queries: background loss (target = 0) ---
            all_query_idx = set(range(num_queries))
            matched_set = set(matched_pred_idx.tolist())
            unmatched_idx = sorted(all_query_idx - matched_set)

            if len(unmatched_idx) > 0:
                unmatched_idx_t = torch.tensor(unmatched_idx, dtype=torch.int64, device=query_masks.device)
                unmatched_pred = pred_all[unmatched_idx_t].flatten(1)    # [U, hw]
                unmatched_tgt = torch.zeros_like(unmatched_pred)
                total_bce = total_bce + sigmoid_bce_loss(unmatched_pred, unmatched_tgt)
                total_dice = total_dice + dice_loss(unmatched_pred, unmatched_tgt)

            num_valid_samples += 1

        # Average over valid samples in the batch
        if num_valid_samples > 0:
            total_bce = total_bce / num_valid_samples
            total_dice = total_dice / num_valid_samples

        losses = {
            "loss_instance": total_bce + total_dice,
        }
        return losses

    def loss_contrastive(self, outputs, targets, indices):
        """Contrastive loss on query_vs_sim using Hungarian matching results.

        Matched queries -> target = 1 (high V-L similarity expected).
        Unmatched queries -> target = 0 (low V-L similarity expected).
        Empty samples -> all targets = 0.
        """
        query_vs_sim = outputs["query_vs_sim"]  # [B, Q]
        bs, num_queries = query_vs_sim.shape

        target = torch.zeros_like(query_vs_sim)
        for b in range(bs):
            if targets[b]["empty"]:
                continue  # all zeros
            matched_pred_idx, _ = indices[b]
            if len(matched_pred_idx) > 0:
                target[b, matched_pred_idx] = 1.0

        loss = F.binary_cross_entropy_with_logits(query_vs_sim, target)
        return {"loss_contrastive": loss}

    def forward(self, outputs, targets):
        # Compute all the requested losses
        losses = {}
        losses.update(self.loss_masks_refer(outputs, targets))

        # Instance-level losses (Hungarian matching computed once)
        if self.matcher is not None:
            query_masks = outputs["query_masks"]
            gt_masks_list = [t["masks"] for t in targets]
            indices = self.matcher(query_masks, gt_masks_list)

            losses.update(self.loss_instance_masks(outputs, targets, indices))
            losses.update(self.loss_contrastive(outputs, targets, indices))

        return losses
