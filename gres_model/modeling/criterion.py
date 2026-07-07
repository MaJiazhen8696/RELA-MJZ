import torch
import torch.nn.functional as F
from torch import nn

from ..utils.point_features import point_sample, get_uncertain_point_coords_with_randomness


def sigmoid_bce_loss(inputs: torch.Tensor, targets: torch.Tensor):
    return F.binary_cross_entropy_with_logits(inputs.float(), targets.float(), reduction="mean")


def dice_loss(inputs: torch.Tensor, targets: torch.Tensor):
    inputs = inputs.float().sigmoid()
    targets = targets.float()
    numerator = 2 * (inputs * targets).sum(dim=-1)
    denominator = inputs.sum(dim=-1) + targets.sum(dim=-1)
    return (1 - (numerator + 1) / (denominator + 1)).mean()


def calculate_uncertainty(logits: torch.Tensor):
    return -torch.abs(logits)


class ReferringCriterion(nn.Module):
    def __init__(
        self,
        weight_dict,
        matcher,
        num_points: int = 12544,
        oversample_ratio: float = 3.0,
        importance_sample_ratio: float = 0.75,
    ):
        super().__init__()
        self.weight_dict = weight_dict
        self.matcher = matcher
        self.num_points = num_points
        self.oversample_ratio = oversample_ratio
        self.importance_sample_ratio = importance_sample_ratio

    def loss_instance_masks(self, outputs, targets, indices):
        query_masks = outputs["query_masks"]
        matched_bce = query_masks.sum() * 0.0
        matched_dice = query_masks.sum() * 0.0
        num_matched_samples = 0

        for b, (matched_pred_idx, matched_gt_idx) in enumerate(indices):
            if len(matched_pred_idx) == 0:
                continue

            pred = query_masks[b, matched_pred_idx][:, None].float()
            gt = targets[b]["masks"][matched_gt_idx].to(pred)[:, None].float()

            with torch.no_grad():
                point_coords = get_uncertain_point_coords_with_randomness(
                    pred,
                    calculate_uncertainty,
                    self.num_points,
                    self.oversample_ratio,
                    self.importance_sample_ratio,
                )
                point_labels = point_sample(gt, point_coords, align_corners=False).squeeze(1)

            point_logits = point_sample(pred, point_coords, align_corners=False).squeeze(1)
            num_matched = point_logits.shape[0]
            matched_bce = matched_bce + sigmoid_bce_loss(point_logits, point_labels) * num_matched
            matched_dice = matched_dice + dice_loss(point_logits, point_labels) * num_matched
            num_matched_samples += num_matched

        if num_matched_samples > 0:
            matched_bce = matched_bce / num_matched_samples
            matched_dice = matched_dice / num_matched_samples

        return {
            "loss_inst_matched_bce": matched_bce,
            "loss_inst_matched_dice": matched_dice,
        }

    def loss_gate_matched(self, outputs, targets, indices):
        query_gate_logits = outputs["query_gate_logits"]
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
        return {"loss_gate_matched": loss_gate}

    def forward(self, outputs, targets):
        target_size = targets[0]["masks"].shape[-2:]
        query_masks = F.interpolate(
            outputs["query_masks"].float(),
            size=target_size,
            mode="bilinear",
            align_corners=True,
        ).to(outputs["query_masks"].dtype)
        outputs = dict(outputs)
        outputs["query_masks"] = query_masks

        indices = self.matcher(
            outputs["query_masks"],
            [t["masks"] for t in targets],
            outputs["query_gate_logits"],
        )

        losses = {}
        losses.update(self.loss_instance_masks(outputs, targets, indices))
        losses.update(self.loss_gate_matched(outputs, targets, indices))
        return losses
