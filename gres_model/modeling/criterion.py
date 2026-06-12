import logging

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
    def __init__(self, weight_dict, losses, matcher=None, verification_head=None):
        super().__init__()
        self.weight_dict = weight_dict
        self.losses = losses
        self.matcher = matcher
        # Store as plain attribute to avoid registering as a submodule —
        # the verification_head already lives under the decoder and its
        # parameters are managed there.  Registering it here would cause
        # duplicate parameters in the optimizer / state_dict.
        object.__setattr__(self, "_verification_head", verification_head)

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
    
    def loss_gate_matched(self, outputs, targets, indices):
        """Assignment-aware query gate loss.

        Hungarian matched queries are positives.  All other queries are
        negatives; empty samples naturally have no matched queries, so all
        gates are pushed to zero.
        """
        query_gate_logits = outputs["query_gate_logits"]  # [B, Q]
        gate_targets = torch.zeros_like(query_gate_logits)
        gate_weights = query_gate_logits.new_full(query_gate_logits.shape, 0.1)

        for b, (matched_pred_idx, _) in enumerate(indices):
            if len(matched_pred_idx) > 0:
                gate_targets[b, matched_pred_idx] = 1.0
                gate_weights[b, matched_pred_idx] = 1.0

        loss_gate_per_query = F.binary_cross_entropy_with_logits(
            query_gate_logits,
            gate_targets,
            reduction="none",
        )
        loss_gate = (loss_gate_per_query * gate_weights).sum() / gate_weights.sum().clamp(min=1.0)

        return {
            "loss_gate_matched": loss_gate,
        }

    def _pool_masks_on_features(self, masks, mask_features):
        """Pool per-instance region features with binary masks."""
        if masks.shape[0] == 0:
            return mask_features.new_zeros((0, mask_features.shape[0]))

        feat_h, feat_w = mask_features.shape[-2:]
        resized = F.interpolate(
            masks.unsqueeze(1).float(),
            size=(feat_h, feat_w),
            mode="bilinear",
            align_corners=False,
        ).squeeze(1)
        weight = resized.detach()
        area = weight.sum(dim=[-1, -2]).clamp(min=1.0).unsqueeze(-1)
        return torch.einsum("nhw,chw->nc", weight, mask_features) / area

    def loss_oracle_verification(self, outputs, targets, indices):

        mask_features = outputs["mask_features"]
        query_text_feats = outputs["query_text_feats"]

        all_logits = []
        all_labels = []

        for b, target in enumerate(targets):
            matched_pred_idx, matched_gt_idx = indices[b]
            matched_pred_idx = matched_pred_idx.to(query_text_feats.device)
            matched_gt_idx = matched_gt_idx.to(mask_features.device)
            pos_masks = target["masks"].to(mask_features.device)[matched_gt_idx]
            neg_masks = target.get("candidate_masks", pos_masks[:0]).to(mask_features.device)

            pos_region = self._pool_masks_on_features(pos_masks, mask_features[b])
            neg_region = self._pool_masks_on_features(neg_masks, mask_features[b])
            pos_text = query_text_feats[b, matched_pred_idx]
            neg_text = query_text_feats[b]

            region_list = [pos_region]
            text_list = [pos_text]
            label_list = [pos_region.new_ones((pos_region.shape[0],))]

            if neg_region.shape[0] > 0:
                num_query = neg_text.shape[0]
                num_neg = neg_region.shape[0]
                region_list.append(
                    neg_region[None, :, :].expand(num_query, -1, -1).reshape(num_query * num_neg, -1)
                )
                text_list.append(
                    neg_text[:, None, :].expand(-1, num_neg, -1).reshape(num_query * num_neg, -1)
                )
                label_list.append(pos_region.new_zeros((num_query * num_neg,)))

            region_feats = torch.cat(region_list, dim=0).unsqueeze(0)
            text_feats = torch.cat(text_list, dim=0).unsqueeze(0)
            logits = self._verification_head(
                region_feats,
                text_feats,
            ).squeeze(0)

            labels = torch.cat(label_list, dim=0).to(logits)

            all_logits.append(logits)
            all_labels.append(labels)

        logits = torch.cat(all_logits)
        labels = torch.cat(all_labels)
        loss_per = F.binary_cross_entropy_with_logits(logits, labels, reduction="none")

        pos = labels > 0.5
        neg = ~pos
        if pos.any() and neg.any():
            loss = 0.5 * loss_per[pos].mean() + 0.5 * loss_per[neg].mean()
        elif pos.any():
            loss = loss_per[pos].mean()
        else:
            loss = loss_per[neg].mean()

        return {"loss_oracle_verify": loss}

    def forward(self, outputs, targets):
        # Compute Hungarian matching once, then reuse the same assignment in
        # all query-level losses that need it.
        query_masks = outputs["query_masks"]
        gt_masks_list = [t["masks"] for t in targets]
        indices = self.matcher(query_masks, gt_masks_list)

        losses = {}
        losses.update(self.loss_oracle_verification(outputs, targets, indices))
        losses.update(self.loss_instance_masks(outputs, targets, indices))
        losses.update(self.loss_gate_matched(outputs, targets, indices))

        return losses
