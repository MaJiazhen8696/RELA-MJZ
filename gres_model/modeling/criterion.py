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
        loss_map = {
            'masks': self.loss_masks_refer,
        }
        assert loss in loss_map, f"do you really want to compute {loss} loss?"
        return loss_map[loss](outputs, targets)

    def loss_masks_refer(self, outputs, targets):
        src_masks = outputs["final_masks"]
        src_nt_label = outputs["nt_label"]

        masks = [t["gt_mask_merged"] for t in targets]
        target_masks, valid = nested_tensor_from_tensor_list(masks).decompose()
        target_masks = target_masks.to(src_masks)

        target_nts = torch.stack([t["empty"] for t in targets])

        h, w = target_masks.shape[-2:]
        src_masks = F.interpolate(src_masks, (h, w), mode='bilinear', align_corners=False)

        weight = torch.FloatTensor([0.9, 1.1]).to(src_masks)
        target_masks_float = target_masks.float()
        with torch.cuda.amp.autocast(enabled=False):
            loss_final_mask = F.binary_cross_entropy(
                src_masks.float().clamp(1e-6, 1 - 1e-6),
                target_masks_float.float(),
                reduction="none",
            )
        pixel_weight = target_masks_float * weight[1] + (1 - target_masks_float) * weight[0]
        loss_final_mask = (loss_final_mask * pixel_weight).sum() / pixel_weight.sum().clamp(min=1.0)

        loss_mask = \
            loss_final_mask + \
            refer_ce_loss_jit(src_nt_label, target_nts, weight) * 0.1

        losses = {
            "loss_mask": loss_mask,
        }

        del src_masks
        del target_masks
        return losses

    def loss_instance_masks(self, outputs, targets, indices):
        """Instance-level mask loss with Hungarian matching.

        Returns separate losses so they can be logged and weighted independently.
        """
        query_masks = outputs["query_masks"]   # [B, Q, H, W]
        bs, num_queries, h, w = query_masks.shape

        gt_masks_list = [t["masks"] for t in targets]  # List[[N_i, H_gt, W_gt]]

        matched_bce = torch.tensor(0.0, device=query_masks.device)
        matched_dice = torch.tensor(0.0, device=query_masks.device)
        bg_bce = torch.tensor(0.0, device=query_masks.device)
        bg_dice = torch.tensor(0.0, device=query_masks.device)
        num_matched_samples = 0
        num_bg_samples = 0

        for b in range(bs):
            is_empty = targets[b]["empty"]
            pred_all = query_masks[b]  # [Q, H, W]

            if is_empty:
                pred_flat = pred_all.flatten(1)
                tgt_flat = torch.zeros_like(pred_flat)
                bg_bce = bg_bce + sigmoid_bce_loss(pred_flat, tgt_flat)
                bg_dice = bg_dice + dice_loss(pred_flat, tgt_flat)
                num_bg_samples += 1
                continue

            matched_pred_idx, matched_gt_idx = indices[b]
            gt = gt_masks_list[b]

            if gt.shape[0] == 0:
                continue

            gt_resized = F.interpolate(
                gt.unsqueeze(1).float(), size=(h, w),
                mode="bilinear", align_corners=False,
            ).squeeze(1)

            # --- Matched pairs ---
            if len(matched_pred_idx) > 0:
                matched_pred = pred_all[matched_pred_idx].flatten(1)
                matched_gt = gt_resized[matched_gt_idx].flatten(1)
                matched_bce = matched_bce + sigmoid_bce_loss(matched_pred, matched_gt)
                matched_dice = matched_dice + dice_loss(matched_pred, matched_gt)
                num_matched_samples += 1

            # --- Unmatched queries: background ---
            all_query_idx = set(range(num_queries))
            matched_set = set(matched_pred_idx.tolist())
            unmatched_idx = sorted(all_query_idx - matched_set)

            if len(unmatched_idx) > 0:
                unmatched_idx_t = torch.tensor(unmatched_idx, dtype=torch.int64, device=query_masks.device)
                unmatched_pred = pred_all[unmatched_idx_t].flatten(1)
                unmatched_tgt = torch.zeros_like(unmatched_pred)
                bg_bce = bg_bce + sigmoid_bce_loss(unmatched_pred, unmatched_tgt)
                bg_dice = bg_dice + dice_loss(unmatched_pred, unmatched_tgt)
                num_bg_samples += 1

        if num_matched_samples > 0:
            matched_bce = matched_bce / num_matched_samples
            matched_dice = matched_dice / num_matched_samples
        if num_bg_samples > 0:
            bg_bce = bg_bce / num_bg_samples
            bg_dice = bg_dice / num_bg_samples

        return {
            "loss_inst_matched_bce": matched_bce,
            "loss_inst_matched_dice": matched_dice,
            "loss_inst_bg": bg_bce + bg_dice,
        }

    def loss_contrastive(self, outputs, targets, indices):
        """Contrastive loss on query gate logits using Hungarian matching results.

        Matched queries -> target = 1 (high V-L similarity expected).
        Unmatched queries -> target = 0 (low V-L similarity expected).
        Empty samples -> all targets = 0.
        """
        query_gate_logits = outputs["query_gate_logits"]  # [B, Q]
        bs, num_queries = query_gate_logits.shape

        target = torch.zeros_like(query_gate_logits)
        for b in range(bs):
            if targets[b]["empty"]:
                continue  # all zeros
            matched_pred_idx, _ = indices[b]
            if len(matched_pred_idx) > 0:
                target[b, matched_pred_idx] = 1.0

        loss_per_query = F.binary_cross_entropy_with_logits(
            query_gate_logits,
            target,
            reduction="none",
        )

        pos_mask = target > 0.5
        neg_mask = ~pos_mask

        if pos_mask.any():
            pos_loss = loss_per_query[pos_mask].mean()
            neg_loss = loss_per_query[neg_mask].mean()
            loss = 0.5 * pos_loss + 0.5 * neg_loss
        else:
            loss = loss_per_query[neg_mask].mean()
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
