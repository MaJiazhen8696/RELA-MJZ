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


def _assert_finite(name, tensor):
    if tensor is None or not torch.is_tensor(tensor) or tensor.numel() == 0:
        return
    if not tensor.is_floating_point() and not tensor.is_complex():
        return

    finite = torch.isfinite(tensor)
    if finite.all():
        return

    finite_count = finite.sum().item()
    numel = tensor.numel()
    finite_values = tensor.detach()[finite]
    if finite_values.numel() > 0:
        min_val = finite_values.min().item()
        max_val = finite_values.max().item()
        mean_val = finite_values.float().mean().item()
    else:
        min_val = float("nan")
        max_val = float("nan")
        mean_val = float("nan")

    raise FloatingPointError(
        f"Non-finite tensor at {name}; "
        f"shape={tuple(tensor.shape)}, dtype={tensor.dtype}, "
        f"finite={finite_count}/{numel}, "
        f"min={min_val:.6g}, max={max_val:.6g}, mean={mean_val:.6g}"
    )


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


def sigmoid_focal_loss(
        inputs: torch.Tensor,
        targets: torch.Tensor,
        gamma: float = 2.0):
    """Binary focal loss on logits."""
    inputs = inputs.float()
    targets = targets.float()
    prob = inputs.sigmoid()
    ce_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction="none")
    p_t = prob * targets + (1 - prob) * (1 - targets)
    return (ce_loss * ((1 - p_t) ** gamma)).mean()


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
        loss_map = {
            'masks': self.loss_masks_refer,
        }
        assert loss in loss_map, f"do you really want to compute {loss} loss?"
        return loss_map[loss](outputs, targets)

    def loss_masks_refer(self, outputs, targets):
        src_masks = outputs["final_masks"]
        src_nt_label = outputs["nt_label"]
        _assert_finite("criterion.loss_masks_refer::src_masks", src_masks)
        _assert_finite("criterion.loss_masks_refer::src_nt_label", src_nt_label)

        masks = [t["gt_mask_merged"] for t in targets]
        target_masks, valid = nested_tensor_from_tensor_list(masks).decompose()
        target_masks = target_masks.to(src_masks)
        _assert_finite("criterion.loss_masks_refer::target_masks", target_masks)

        target_nts = torch.stack([t["empty"] for t in targets])

        h, w = target_masks.shape[-2:]
        src_masks = F.interpolate(src_masks, (h, w), mode='bilinear', align_corners=False)
        _assert_finite("criterion.loss_masks_refer::src_masks_resized", src_masks)

        weight = torch.FloatTensor([0.9, 1.1]).to(src_masks)
        target_masks_float = target_masks.float()
        with torch.cuda.amp.autocast(enabled=False):
            loss_final_mask = F.binary_cross_entropy(
                src_masks.float().clamp(1e-6, 1 - 1e-6),
                target_masks_float.float(),
                reduction="none",
            )
        _assert_finite("criterion.loss_masks_refer::loss_final_mask_per_pixel", loss_final_mask)
        pixel_weight = target_masks_float * weight[1] + (1 - target_masks_float) * weight[0]
        loss_final_mask = (loss_final_mask * pixel_weight).sum() / pixel_weight.sum().clamp(min=1.0)
        _assert_finite("criterion.loss_masks_refer::loss_final_mask", loss_final_mask)

        loss_mask = \
            loss_final_mask + \
            refer_ce_loss_jit(src_nt_label, target_nts, weight) * 0.1
        _assert_finite("criterion.loss_masks_refer::loss_mask", loss_mask)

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
        _assert_finite("criterion.loss_instance_masks::query_masks", query_masks)
        bs, num_queries, h, w = query_masks.shape

        gt_masks_list = [t["masks"] for t in targets]  # List[[N_i, H_gt, W_gt]]

        matched_bce = torch.tensor(0.0, device=query_masks.device)
        matched_dice = torch.tensor(0.0, device=query_masks.device)
        unmatched_bce = torch.tensor(0.0, device=query_masks.device)
        unmatched_dice = torch.tensor(0.0, device=query_masks.device)
        num_matched_samples = 0
        num_unmatched_samples = 0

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
                _assert_finite("criterion.loss_instance_masks::matched_pred", matched_pred)
                _assert_finite("criterion.loss_instance_masks::matched_gt", matched_gt)
                num_matched = matched_pred.shape[0]
                matched_bce = matched_bce + sigmoid_bce_loss(matched_pred, matched_gt) * num_matched
                matched_dice = matched_dice + dice_loss(matched_pred, matched_gt) * num_matched
                num_matched_samples += num_matched

            # --- Unmatched queries: push to all-zeros ---
            all_query_idx = set(range(num_queries))
            matched_set = set(matched_pred_idx.tolist())
            unmatched_idx = sorted(all_query_idx - matched_set)

            if len(unmatched_idx) > 0:
                unmatched_idx_t = torch.tensor(unmatched_idx, dtype=torch.int64, device=query_masks.device)
                unmatched_pred = pred_all[unmatched_idx_t].flatten(1)
                unmatched_tgt = torch.zeros_like(unmatched_pred)
                _assert_finite("criterion.loss_instance_masks::unmatched_pred", unmatched_pred)
                n_unmatched = len(unmatched_idx)
                unmatched_bce = unmatched_bce + sigmoid_bce_loss(unmatched_pred, unmatched_tgt) * n_unmatched
                unmatched_dice = unmatched_dice + dice_loss(unmatched_pred, unmatched_tgt) * n_unmatched
                num_unmatched_samples += n_unmatched

        if num_matched_samples > 0:
            matched_bce = matched_bce / num_matched_samples
            matched_dice = matched_dice / num_matched_samples
        if num_unmatched_samples > 0:
            unmatched_bce = unmatched_bce / num_unmatched_samples
            unmatched_dice = unmatched_dice / num_unmatched_samples

        return {
            "loss_inst_matched_bce": matched_bce,
            "loss_inst_matched_dice": matched_dice,
            "loss_unmatched_suppress": unmatched_bce + unmatched_dice,
        }
    
    def loss_gate_matched(self, outputs, targets, indices):
        """Assignment-aware query gate loss.

        Hungarian matched queries are positives.  All other queries are
        negatives; empty samples naturally have no matched queries, so all
        gates are pushed to zero.
        """
        query_gate_logits = outputs["query_gate_logits"]  # [B, Q]
        _assert_finite("criterion.loss_gate_matched::query_gate_logits", query_gate_logits)
        gate_targets = torch.zeros_like(query_gate_logits)

        for b, (matched_pred_idx, _) in enumerate(indices):
            if len(matched_pred_idx) > 0:
                gate_targets[b, matched_pred_idx] = 1.0

        loss_gate = sigmoid_focal_loss(query_gate_logits, gate_targets, gamma=2.0)
        _assert_finite("criterion.loss_gate_matched::loss_gate", loss_gate)

        target_empty = torch.stack([t["empty"] for t in targets]).to(query_gate_logits.device).bool()
        if target_empty.any():
            empty_logits = query_gate_logits[target_empty]
            empty_max_logits = empty_logits.max(dim=1).values
            loss_empty_suppress = F.binary_cross_entropy_with_logits(
                empty_max_logits,
                torch.zeros_like(empty_max_logits),
            )
        else:
            loss_empty_suppress = query_gate_logits.sum() * 0.0
        _assert_finite("criterion.loss_gate_matched::loss_empty_suppress", loss_empty_suppress)

        return {
            "loss_gate_matched": loss_gate,
            "loss_empty_suppress": loss_empty_suppress,
        }

    def _pool_masks_on_features(self, masks, mask_features):
        """Pool per-instance region features with binary masks."""
        _assert_finite("criterion._pool_masks_on_features::masks", masks)
        _assert_finite("criterion._pool_masks_on_features::mask_features", mask_features)
        if masks.shape[0] == 0:
            return mask_features.new_zeros((0, mask_features.shape[0]))

        feat_h, feat_w = mask_features.shape[-2:]
        resized = F.interpolate(
            masks.unsqueeze(1).float(),
            size=(feat_h, feat_w),
            mode="bilinear",
            align_corners=False,
        ).squeeze(1)
        _assert_finite("criterion._pool_masks_on_features::resized", resized)
        weight = resized.detach()
        area = weight.sum(dim=[-1, -2]).clamp(min=1.0).unsqueeze(-1)
        _assert_finite("criterion._pool_masks_on_features::area", area)
        pooled = torch.einsum("nhw,chw->nc", weight, mask_features) / area
        _assert_finite("criterion._pool_masks_on_features::pooled", pooled)
        return pooled

    def loss_oracle_verification(self, outputs, targets):
        """Train verifier on oracle GT/candidate/background regions.

        Positive regions: current expression's GT masks.
        Negative regions: (1) candidate masks from other expressions,
                          (2) background region (area not covered by any
                              GT or candidate mask), so the head learns
                              to output low scores for background inputs.
        """
        mask_features = outputs["mask_features"]
        token_feats = outputs["token_feats"]
        token_padding_mask = outputs["token_padding_mask"]
        _assert_finite("criterion.loss_oracle_verification::mask_features", mask_features)
        _assert_finite("criterion.loss_oracle_verification::token_feats", token_feats)

        all_logits = []
        all_labels = []

        for b, target in enumerate(targets):
            pos_masks = target["masks"].to(mask_features.device)
            neg_masks = target.get("candidate_masks", pos_masks[:0]).to(mask_features.device)
            _assert_finite("criterion.loss_oracle_verification::pos_masks", pos_masks)
            _assert_finite("criterion.loss_oracle_verification::neg_masks", neg_masks)

            max_neg = max(pos_masks.shape[0] * 3, 4)
            if neg_masks.shape[0] > max_neg:
                neg_idx = torch.randperm(neg_masks.shape[0], device=neg_masks.device)[:max_neg]
                neg_masks = neg_masks[neg_idx]

            pos_region = self._pool_masks_on_features(pos_masks, mask_features[b])
            neg_region = self._pool_masks_on_features(neg_masks, mask_features[b])
            _assert_finite("criterion.loss_oracle_verification::pos_region", pos_region)
            _assert_finite("criterion.loss_oracle_verification::neg_region", neg_region)
            if pos_region.shape[0] + neg_region.shape[0] == 0:
                continue

            region_feats = torch.cat([pos_region, neg_region], dim=0).unsqueeze(0)
            _assert_finite("criterion.loss_oracle_verification::region_feats", region_feats)
            with torch.cuda.amp.autocast(enabled=False):
                logits = self._verification_head(
                    region_feats.float(),
                    token_feats[b:b + 1].float(),
                    token_mask=token_padding_mask[b:b + 1],
                ).squeeze(0)
            _assert_finite("criterion.loss_oracle_verification::logits", logits)

            labels = logits.new_zeros(logits.shape)
            if pos_region.shape[0] > 0:
                labels[:pos_region.shape[0]] = 1.0

            all_logits.append(logits)
            all_labels.append(labels)
        logits = torch.cat(all_logits)
        labels = torch.cat(all_labels)
        _assert_finite("criterion.loss_oracle_verification::all_logits", logits)
        loss_per = F.binary_cross_entropy_with_logits(logits, labels, reduction="none")
        _assert_finite("criterion.loss_oracle_verification::loss_per", loss_per)

        pos = labels > 0.5
        neg = ~pos
        if pos.any() and neg.any():
            loss = 0.5 * loss_per[pos].mean() + 0.5 * loss_per[neg].mean()
        elif pos.any():
            loss = loss_per[pos].mean()
        else:
            loss = loss_per[neg].mean()
        _assert_finite("criterion.loss_oracle_verification::loss", loss)

        return {"loss_oracle_verify": loss}

    def forward(self, outputs, targets):
        # Compute Hungarian matching once, then reuse the same assignment in
        # all query-level losses that need it.
        query_masks = outputs["query_masks"]
        _assert_finite("criterion.forward::query_masks", query_masks)
        gt_masks_list = [t["masks"] for t in targets]
        indices = self.matcher(query_masks, gt_masks_list)

        losses = {}
        losses.update(self.loss_masks_refer(outputs, targets))
        losses.update(self.loss_oracle_verification(outputs, targets))
        losses.update(self.loss_instance_masks(outputs, targets, indices))
        losses.update(self.loss_gate_matched(outputs, targets, indices))

        return losses
