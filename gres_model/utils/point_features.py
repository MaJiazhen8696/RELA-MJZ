import torch
from torch.nn import functional as F


def point_sample(input, point_coords, **kwargs):
    if point_coords.dim() == 3:
        point_coords = point_coords.unsqueeze(2)
        return F.grid_sample(input, 2.0 * point_coords - 1.0, **kwargs).squeeze(3)
    return F.grid_sample(input, 2.0 * point_coords - 1.0, **kwargs)


def get_uncertain_point_coords_with_randomness(
    coarse_logits,
    uncertainty_func,
    num_points,
    oversample_ratio,
    importance_sample_ratio,
):
    num_boxes = coarse_logits.shape[0]
    num_sampled = int(num_points * oversample_ratio)
    num_uncertain_points = int(num_points * importance_sample_ratio)
    num_random_points = num_points - num_uncertain_points

    point_coords = torch.rand(num_boxes, num_sampled, 2, device=coarse_logits.device)
    point_logits = point_sample(coarse_logits, point_coords, align_corners=False)
    point_uncertainties = uncertainty_func(point_logits)

    idx = torch.topk(point_uncertainties[:, 0, :], k=num_uncertain_points, dim=1)[1]
    shift = num_sampled * torch.arange(num_boxes, dtype=torch.long, device=coarse_logits.device)
    idx = idx + shift[:, None]
    uncertain_coords = point_coords.view(-1, 2)[idx.reshape(-1)].view(num_boxes, num_uncertain_points, 2)
    random_coords = torch.rand(num_boxes, num_random_points, 2, device=coarse_logits.device)
    return torch.cat([uncertain_coords, random_coords], dim=1)
