from typing import Optional, Tuple

import torch
from torch import Tensor, nn


class TokenConditionedQueryInitializer(nn.Module):
    def __init__(self, hidden_dim: int, nheads: int):
        super().__init__()
        self.cross_attn = nn.MultiheadAttention(hidden_dim, nheads, dropout=0.0)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.delta_proj = nn.Linear(hidden_dim, hidden_dim)
        self.gamma1 = nn.Parameter(1e-4 * torch.ones(hidden_dim))
        self.gamma2 = nn.Parameter(1e-4 * torch.ones(hidden_dim))

        self._reset_parameters()

    def _reset_parameters(self):
        for p in self.cross_attn.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
            else:
                nn.init.zeros_(p)

        for layer in self.ffn:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.zeros_(layer.bias)

        nn.init.xavier_uniform_(self.delta_proj.weight)
        nn.init.zeros_(self.delta_proj.bias)

    def _build_language_memory(
        self,
        lang_tokens: Tensor,
        lang_key_padding_mask: Optional[Tensor] = None,
        sentence_feature: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Optional[Tensor], Tensor]:
        if sentence_feature is not None:
            sentence_token = sentence_feature.unsqueeze(1)
        elif lang_key_padding_mask is None:
            sentence_token = lang_tokens.mean(dim=1, keepdim=True)
        else:
            valid_mask = (~lang_key_padding_mask).unsqueeze(-1).type_as(lang_tokens)
            valid_count = valid_mask.sum(dim=1, keepdim=True).clamp_min(1.0)
            sentence_token = (lang_tokens * valid_mask).sum(dim=1, keepdim=True) / valid_count

        if lang_key_padding_mask is None:
            memory_tokens = torch.cat([sentence_token, lang_tokens], dim=1).transpose(0, 1)
            return memory_tokens, None, lang_tokens

        sentence_mask = torch.zeros(
            (lang_key_padding_mask.shape[0], 1),
            dtype=torch.bool,
            device=lang_key_padding_mask.device,
        )
        lang_memory = torch.cat([sentence_token, lang_tokens], dim=1)
        memory_padding_mask = torch.cat([sentence_mask, lang_key_padding_mask], dim=1)
        return lang_memory.transpose(0, 1), memory_padding_mask, lang_tokens

    def forward(
        self,
        query_content: Tensor,
        query_pos: Tensor,
        lang_tokens: Tensor,
        lang_key_padding_mask: Optional[Tensor] = None,
        sentence_feature: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor, Tensor]:
        lang_memory, lang_key_padding_mask, token_features = self._build_language_memory(
            lang_tokens,
            lang_key_padding_mask=lang_key_padding_mask,
            sentence_feature=sentence_feature,
        )
        attended_tokens, attn_weights = self.cross_attn(
            query=self.norm1(query_content) + query_pos,
            key=lang_memory,
            value=lang_memory,
            key_padding_mask=lang_key_padding_mask,
            need_weights=True,
        )
        token_align = attn_weights[..., 1:]
        token_align = token_align / token_align.sum(dim=-1, keepdim=True).clamp_min(1e-6)

        fused_query = query_content + attended_tokens * self.gamma1.view(1, 1, -1)
        delta_query = self.delta_proj(self.ffn(self.norm2(fused_query)))
        updated_query = fused_query + delta_query * self.gamma2.view(1, 1, -1)
        return updated_query, token_align, token_features
