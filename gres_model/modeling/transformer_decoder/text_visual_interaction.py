import torch
from torch import nn


class TextVisualInteraction(nn.Module):
    def __init__(self, hidden_dim, visual_dim):
        super().__init__()
        relation_dim = hidden_dim // 4
        self.scale = relation_dim ** -0.5
        self.visual_proj = nn.Linear(visual_dim, hidden_dim)
        self.rel_q = nn.Linear(hidden_dim, relation_dim)
        self.rel_k = nn.Linear(hidden_dim, relation_dim)
        self.vis_q = nn.Linear(hidden_dim, relation_dim)
        self.vis_k = nn.Linear(hidden_dim, relation_dim)
        self.vis_v = nn.Linear(hidden_dim, hidden_dim)
        self.rel_out = nn.Linear(hidden_dim, hidden_dim)
        self.vis_out = nn.Linear(hidden_dim, hidden_dim, False)
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, text, text_mask, visual, visual_pos):
        valid = text_mask.squeeze(-1).bool()
        visual = visual.flatten(2).transpose(1, 2)
        visual = self.visual_proj(visual)
        visual_pos = visual_pos.transpose(0, 1)

        rel_logits = torch.matmul(
            self.rel_q(text), self.rel_k(text).transpose(-1, -2),
        ) * self.scale
        rel_logits = rel_logits.masked_fill(
            ~valid[:, None, :], torch.finfo(rel_logits.dtype).min,
        )
        relation = rel_logits.softmax(dim=-1)
        relation = relation * valid[:, :, None].to(relation.dtype)

        align_logits = torch.matmul(
            self.vis_q(text), self.vis_k(visual + visual_pos).transpose(-1, -2),
        ) * self.scale
        alignment = align_logits.softmax(dim=-1)
        alignment = alignment * valid[:, :, None].to(alignment.dtype)

        text_visual = torch.matmul(alignment, self.vis_v(visual))
        related_visual = torch.matmul(relation, text_visual)
        text_visual = self.norm(text_visual + self.rel_out(related_visual))
        text_visual = text_visual * valid[:, :, None].to(text_visual.dtype)

        visual_delta = torch.matmul(alignment.transpose(-1, -2), text_visual)
        return self.vis_out(visual_delta).transpose(0, 1)
