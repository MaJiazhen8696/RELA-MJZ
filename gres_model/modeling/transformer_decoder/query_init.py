import torch
from torch import nn


class TokenConditionedQueryInitializer(nn.Module):
    def __init__(self, hidden_dim: int, nheads: int):
        super().__init__()
        self.null_token = nn.Parameter(torch.zeros(1, 1, hidden_dim))
        self.cross_attn = nn.MultiheadAttention(hidden_dim, nheads, dropout=0.0)
        self.norm1 = nn.LayerNorm(hidden_dim)

        self._reset_parameters()

    def _reset_parameters(self):
        nn.init.zeros_(self.null_token)
        for p in self.cross_attn.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
            else:
                nn.init.zeros_(p)

    def _build_language_memory(self, lang_tokens, lang_key_padding_mask, sentence_feature):
        batch_size = lang_tokens.shape[0]
        sentence_token = sentence_feature.unsqueeze(1)
        null_token = self.null_token.expand(batch_size, -1, -1)
        special_token_mask = torch.zeros(
            (batch_size, 2),
            dtype=torch.bool,
            device=lang_tokens.device,
        )
        lang_memory = torch.cat([sentence_token, null_token, lang_tokens], dim=1)
        memory_padding_mask = torch.cat([special_token_mask, lang_key_padding_mask], dim=1)
        return lang_memory.transpose(0, 1), memory_padding_mask, lang_tokens, lang_key_padding_mask

    def forward(self, query_content, query_pos, lang_tokens, lang_key_padding_mask, sentence_feature):
        lang_memory, memory_padding_mask, token_features, token_padding_mask = self._build_language_memory(
            lang_tokens,
            lang_key_padding_mask=lang_key_padding_mask,
            sentence_feature=sentence_feature,
        )
        attended_tokens, attn_weights = self.cross_attn(
            query=self.norm1(query_content) + query_pos,
            key=lang_memory,
            value=lang_memory,
            key_padding_mask=memory_padding_mask,
            need_weights=True,
        )
        null_align = attn_weights[..., 1]
        token_align = attn_weights[..., 2:]
        token_align = token_align.masked_fill(token_padding_mask.unsqueeze(1), 0.0)
        token_align = token_align / token_align.sum(dim=-1, keepdim=True).clamp_min(1e-6)

        fused_query = query_content + attended_tokens
        return fused_query, token_align, token_features, null_align
