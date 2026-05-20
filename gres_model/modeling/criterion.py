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
        empty_bg_bce = torch.tensor(0.0, device=query_masks.device)
        empty_bg_dice = torch.tensor(0.0, device=query_masks.device)
        unmatched_bce = torch.tensor(0.0, device=query_masks.device)
        unmatched_dice = torch.tensor(0.0, device=query_masks.device)
        num_matched_samples = 0
        num_empty_bg_samples = 0
        num_unmatched_samples = 0

        for b in range(bs):
            is_empty = targets[b]["empty"]
            pred_all = query_masks[b]  # [Q, H, W]

            if is_empty:
                pred_flat = pred_all.flatten(1)
                tgt_flat = torch.zeros_like(pred_flat)
                empty_bg_bce = empty_bg_bce + sigmoid_bce_loss(pred_flat, tgt_flat)
                empty_bg_dice = empty_bg_dice + dice_loss(pred_flat, tgt_flat)
                num_empty_bg_samples += 1
                continue

            matched_pred_idx, matched_gt_idx = indices[b]
            gt = gt_masks_list[b]

            gt_resized = F.interpolate(
                gt.unsqueeze(1).float(), size=(h, w),
                mode="bilinear", align_corners=False,
            ).squeeze(1)

            # --- Matched pairs ---
            if len(matched_pred_idx) > 0:
                matched_pred = pred_all[matched_pred_idx].flatten(1)
                matched_gt = gt_resized[matched_gt_idx].flatten(1)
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
                n_unmatched = len(unmatched_idx)
                unmatched_bce = unmatched_bce + sigmoid_bce_loss(unmatched_pred, unmatched_tgt) * n_unmatched
                unmatched_dice = unmatched_dice + dice_loss(unmatched_pred, unmatched_tgt) * n_unmatched
                num_unmatched_samples += n_unmatched

        if num_matched_samples > 0:
            matched_bce = matched_bce / num_matched_samples
            matched_dice = matched_dice / num_matched_samples
        if num_empty_bg_samples > 0:
            empty_bg_bce = empty_bg_bce / num_empty_bg_samples
            empty_bg_dice = empty_bg_dice / num_empty_bg_samples
        if num_unmatched_samples > 0:
            unmatched_bce = unmatched_bce / num_unmatched_samples
            unmatched_dice = unmatched_dice / num_unmatched_samples

        return {
            "loss_inst_matched_bce": matched_bce,
            "loss_inst_matched_dice": matched_dice,
            "loss_empty_bg": empty_bg_bce + empty_bg_dice,
            "loss_unmatched_suppress": unmatched_bce + unmatched_dice,
        }

    def loss_empty_gate(self, outputs, targets):
        """Push ALL query gates toward 0 for empty (no-target) expressions.

        This is the only clean, noise-free gate suppression: for empty samples
        there is no Hungarian matching involved, so labels are exact.
        For non-empty samples, gate supervision comes from:
          - oracle_verify training the verification_head's discrimination
          - loss_final_mask gradient through noisy-or
        We do NOT suppress non-empty unmatched gates here because duplicate
        positive queries would receive contradictory gradients to oracle_verify.
        """
        query_gate_logits = outputs["query_gate_logits"]  # [B, Q]

        loss = torch.tensor(0.0, device=query_gate_logits.device)
        count = 0

        for b in range(len(targets)):
            if not targets[b]["empty"]:
                continue
            loss = loss + F.binary_cross_entropy_with_logits(
                query_gate_logits[b],
                torch.zeros_like(query_gate_logits[b]),
            )
            count += 1

        if count > 0:
            loss = loss / count

        return {"loss_empty_gate": loss}

    def loss_gate_exist(self, outputs, targets):
        """Image-expression existence loss derived from query gates."""
        query_gate_logits = outputs["query_gate_logits"]  # [B, Q]
        target_empty = torch.stack([t["empty"] for t in targets]).to(query_gate_logits)
        target_exist = 1.0 - target_empty.float()
        exist_logit = query_gate_logits.max(dim=1).values
        loss = F.binary_cross_entropy_with_logits(exist_logit, target_exist)
        return {"loss_gate_exist": loss}

    def _pool_masks_on_features(self, masks, mask_features):
        """Pool per-instance region features with binary masks."""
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

        all_logits = []
        all_labels = []

        for b, target in enumerate(targets):
            pos_masks = target["masks"].to(mask_features.device)
            neg_masks = target.get("candidate_masks", pos_masks[:0]).to(mask_features.device)

            max_neg = max(pos_masks.shape[0] * 3, 4)
            if neg_masks.shape[0] > max_neg:
                neg_idx = torch.randperm(neg_masks.shape[0], device=neg_masks.device)[:max_neg]
                neg_masks = neg_masks[neg_idx]

            pos_region = self._pool_masks_on_features(pos_masks, mask_features[b])
            neg_region = self._pool_masks_on_features(neg_masks, mask_features[b])

            # --- Background region: area not covered by any GT or candidate ---
            feat_h, feat_w = mask_features.shape[-2:]
            all_fg_masks = torch.cat([pos_masks, neg_masks], dim=0) if (
                pos_masks.shape[0] + neg_masks.shape[0] > 0
            ) else pos_masks
            if all_fg_masks.shape[0] > 0:
                fg_union = F.interpolate(
                    all_fg_masks.unsqueeze(1).float(),
                    size=(feat_h, feat_w),
                    mode="bilinear", align_corners=False,
                ).squeeze(1).sum(dim=0).clamp(max=1.0)
            else:
                fg_union = torch.zeros(feat_h, feat_w, device=mask_features.device)
            bg_mask = (1.0 - fg_union).unsqueeze(0)  # [1, H, W]
            bg_area = bg_mask.sum()
            if bg_area > feat_h * feat_w * 0.05:  # at least 5% background
                bg_region = self._pool_masks_on_features(bg_mask, mask_features[b])
            else:
                bg_region = pos_region[:0]  # empty, skip

            # Combine all regions
            regions = [r for r in [pos_region, neg_region, bg_region] if r.shape[0] > 0]
            if len(regions) == 0:
                continue

            region_feats = torch.cat(regions, dim=0).unsqueeze(0)
            logits = self._verification_head(
                region_feats,
                token_feats[b:b + 1],
                token_mask=token_padding_mask[b:b + 1],
            ).squeeze(0)

            labels = logits.new_zeros(logits.shape)
            if pos_region.shape[0] > 0:
                labels[:pos_region.shape[0]] = 1.0
            # neg_region and bg_region labels stay 0

            all_logits.append(logits)
            all_labels.append(labels)

        if len(all_logits) == 0:
            return {"loss_oracle_verify": mask_features.sum() * 0.0}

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
        # Compute all the requested losses
        losses = {}
        losses.update(self.loss_masks_refer(outputs, targets))
        losses.update(self.loss_oracle_verification(outputs, targets))

        # Instance-level losses (Hungarian matching computed once)
        if self.matcher is not None:
            query_masks = outputs["query_masks"]
            gt_masks_list = [t["masks"] for t in targets]
            indices = self.matcher(query_masks, gt_masks_list)

            losses.update(self.loss_instance_masks(outputs, targets, indices))
            losses.update(self.loss_gate_exist(outputs, targets))

        # Gate suppression for empty samples only (clean, no matching noise)
        losses.update(self.loss_empty_gate(outputs, targets))

        return losses
