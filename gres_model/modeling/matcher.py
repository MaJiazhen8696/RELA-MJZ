import torch
from torch import nn
from torch.nn import functional as F
from scipy.optimize import linear_sum_assignment

from ..utils.point_features import point_sample


class HungarianMatcher(nn.Module):
    def __init__(self, cost_bce: float = 5.0, cost_dice: float = 5.0, cost_class: float = 2.0, num_points: int = 12544):
        super().__init__()
        self.cost_bce = cost_bce
        self.cost_dice = cost_dice
        self.cost_class = cost_class
        self.num_points = num_points

    @torch.no_grad()
    def forward(self, pred_masks, gt_masks_list, pred_gate_logits):
        bs, num_queries = pred_masks.shape[:2]
        device = pred_masks.device
        indices = []

        with torch.cuda.amp.autocast(enabled=False):
            pred_masks = pred_masks.float()

            for b in range(bs):
                pred = pred_masks[b]
                gt = gt_masks_list[b].to(device=device, dtype=pred.dtype)
                n_gt = gt.shape[0]

                if n_gt == 0:
                    indices.append((
                        torch.empty(0, dtype=torch.int64, device=device),
                        torch.empty(0, dtype=torch.int64, device=device),
                    ))
                    continue

                point_coords = torch.rand(1, self.num_points, 2, device=device)
                pred_points = point_sample(
                    pred[:, None],
                    point_coords.repeat(num_queries, 1, 1),
                    align_corners=False,
                ).squeeze(1)
                gt_points = point_sample(
                    gt[:, None],
                    point_coords.repeat(n_gt, 1, 1),
                    align_corners=False,
                ).squeeze(1)

                pos_cost = F.binary_cross_entropy_with_logits(
                    pred_points,
                    torch.ones_like(pred_points),
                    reduction="none",
                )
                neg_cost = F.binary_cross_entropy_with_logits(
                    pred_points,
                    torch.zeros_like(pred_points),
                    reduction="none",
                )
                cost_bce = (
                    torch.einsum("qp,np->qn", pos_cost, gt_points)
                    + torch.einsum("qp,np->qn", neg_cost, 1 - gt_points)
                ) / self.num_points

                pred_prob = pred_points.sigmoid()
                numerator = 2 * torch.einsum("qp,np->qn", pred_prob, gt_points)
                denominator = pred_prob.sum(-1)[:, None] + gt_points.sum(-1)[None, :]
                cost_dice = 1 - (numerator + 1) / (denominator + 1)

                gate_cost = -pred_gate_logits[b].float().sigmoid()[:, None].expand(-1, n_gt)
                cost = self.cost_bce * cost_bce + self.cost_dice * cost_dice + self.cost_class * gate_cost

                src_idx, tgt_idx = linear_sum_assignment(cost.cpu().numpy())
                indices.append((
                    torch.as_tensor(src_idx, dtype=torch.int64, device=device),
                    torch.as_tensor(tgt_idx, dtype=torch.int64, device=device),
                ))

        return indices
