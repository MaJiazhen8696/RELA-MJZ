import torch
from torch import nn
from torch.nn import functional as F
from scipy.optimize import linear_sum_assignment


class HungarianMatcher(nn.Module):
    """Hungarian matcher for instance-level mask assignment.

    Computes a cost matrix from predicted query masks and ground-truth
    instance masks using a combination of query class, sigmoid BCE, and Dice
    costs, then solves the optimal bipartite matching with the Hungarian
    algorithm.
    """

    def __init__(self, cost_class: float = 2.0, cost_bce: float = 2.0, cost_dice: float = 5.0):
        """
        Args:
            cost_class: relative weight of positive query class probability.
            cost_bce:  relative weight of sigmoid BCE in the cost matrix.
            cost_dice: relative weight of Dice in the cost matrix.
        """
        super().__init__()
        self.cost_class = cost_class
        self.cost_bce = cost_bce
        self.cost_dice = cost_dice
        assert cost_class > 0 or cost_bce > 0 or cost_dice > 0, "at least one cost must be > 0"

    @torch.no_grad()
    def forward(self, pred_masks, gt_masks_list, pred_logits):
        """Compute optimal query-to-GT matching for every sample in the batch.

        Args:
            pred_masks:    [B, Q, H, W]  predicted mask logits (before sigmoid).
            gt_masks_list: list of length B, each element is a Tensor of
                           shape [N_i, H_gt, W_gt] (binary GT instance masks).
                           N_i can be 0 for no-target samples.
            pred_logits:   [B, Q] query class logits. Higher logits indicate a
                           query is more likely to be a target.

        Returns:
            list of tuples ``(matched_pred_indices, matched_gt_indices)`` of
            length B.  For no-target samples (N_i == 0) both tensors are empty.
        """
        bs, num_queries, h, w = pred_masks.shape
        indices = []

        with torch.cuda.amp.autocast(enabled=False):
            pred_masks_f32 = pred_masks.float()

            for b in range(bs):
                gt = gt_masks_list[b]          # [N_i, H_gt, W_gt]
                n_gt = gt.shape[0]

                # No GT instances -> empty matching
                if n_gt == 0:
                    indices.append((
                        torch.tensor([], dtype=torch.int64),
                        torch.tensor([], dtype=torch.int64),
                    ))
                    continue

                # Resize GT to prediction resolution
                gt_resized = F.interpolate(
                    gt.unsqueeze(1).float(), size=(h, w),
                    mode="bilinear", align_corners=False,
                ).squeeze(1)  # [N_i, h, w]

                pred = pred_masks_f32[b]  # [Q, h, w]

                # Flatten spatial dims: [Q, hw] and [N_i, hw]
                pred_flat = pred.flatten(1)       # [Q, hw]
                gt_flat = gt_resized.flatten(1)   # [N_i, hw]

                # --- Query class cost ---
                cost_class = -pred_logits[b].float().sigmoid()[:, None].expand(-1, n_gt)

                # --- Sigmoid BCE cost ---
                pred_sigmoid = pred_flat.sigmoid()  # [Q, hw]
                pos_cost = F.binary_cross_entropy_with_logits(
                    pred_flat, torch.ones_like(pred_flat), reduction="none")   # [Q, hw]
                neg_cost = F.binary_cross_entropy_with_logits(
                    pred_flat, torch.zeros_like(pred_flat), reduction="none")  # [Q, hw]
                hw = pred_flat.shape[1]
                pos_cost = pos_cost / hw
                neg_cost = neg_cost / hw
                cost_bce = torch.einsum("ni,qi->qn", gt_flat, pos_cost) + \
                            torch.einsum("ni,qi->qn", (1 - gt_flat), neg_cost)

                # --- Dice cost ---
                numerator = 2 * torch.einsum("qi,ni->qn", pred_sigmoid, gt_flat)
                denominator = pred_sigmoid.sum(-1, keepdim=True) + gt_flat.sum(-1, keepdim=True).T
                cost_dice = 1 - (numerator + 1) / (denominator + 1)  # [Q, N_i]

                # Combined cost
                cost = (
                    self.cost_class * cost_class
                    + self.cost_bce * cost_bce
                    + self.cost_dice * cost_dice
                )  # [Q, N_i]

                # Solve with Hungarian algorithm
                row_ind, col_ind = linear_sum_assignment(cost.cpu().numpy())
                indices.append((
                    torch.as_tensor(row_ind, dtype=torch.int64),
                    torch.as_tensor(col_ind, dtype=torch.int64),
                ))

        return indices
