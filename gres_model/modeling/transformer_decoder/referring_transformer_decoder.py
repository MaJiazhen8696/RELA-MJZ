import fvcore.nn.weight_init as weight_init
import torch
from torch import nn
from torch.nn import functional as F

from detectron2.config import configurable
from detectron2.layers import Conv2d, Linear
from detectron2.utils.registry import Registry

from .layer import CrossAttentionLayer, FFNLayer, MLP, SelfAttentionLayer
from .position_encoding import PositionEmbeddingSine

TRANSFORMER_DECODER_REGISTRY = Registry("TRANSFORMER_MODULE")
TRANSFORMER_DECODER_REGISTRY.__doc__ = """
Registry for transformer module.
"""


def _build_text_cross_attention(d_model, nhead, dropout, normalize_before):
    """Build text cross-attention with a learnable null key and zero value.

    PyTorch's ``bias_k``/``bias_v`` are appended after the K/V projections, so
    they implement one extra attention slot without adding a real text token.
    The key is learnable per head (stored as head slices of ``embed_dim``), while
    the corresponding value is fixed to zero. This lets a query assign unused
    softmax mass to a null slot instead of forcing a real text token to become
    an attention sink.
    """
    layer = CrossAttentionLayer(
        d_model=d_model,
        nhead=nhead,
        dropout=dropout,
        normalize_before=normalize_before,
    )
    mha = layer.multihead_attn
    mha.bias_k = nn.Parameter(torch.empty(1, 1, d_model))
    nn.init.xavier_normal_(mha.bias_k)
    mha.bias_v = nn.Parameter(torch.zeros(1, 1, d_model), requires_grad=False)
    return layer


def _drop_null_attention(attn_weights):
    """Remove the synthetic null slot from an attention map used downstream."""
    real_token_weights = attn_weights[..., :-1]
    normalizer = real_token_weights.sum(dim=-1, keepdim=True).clamp_min(1e-6)
    return real_token_weights / normalizer


def build_transformer_decoder(cfg, in_channels, mask_classification=True):
    """
    Build a instance embedding branch from `cfg.MODEL.INS_EMBED_HEAD.NAME`.
    """
    name = cfg.MODEL.MASK_FORMER.TRANSFORMER_DECODER_NAME
    return TRANSFORMER_DECODER_REGISTRY.get(name)(cfg, in_channels, mask_classification)


class InstanceTextVerificationHead(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.region_proj = Linear(hidden_dim, hidden_dim)
        self.token_proj = Linear(hidden_dim, hidden_dim)
        self.region_norm = nn.LayerNorm(hidden_dim)
        self.token_norm = nn.LayerNorm(hidden_dim)
        self.fuse_mlp = nn.Sequential(
            Linear(hidden_dim * 4, hidden_dim),
            nn.ReLU(inplace=True),
            Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            Linear(hidden_dim, 1),
        )
        self.scale = hidden_dim ** -0.5

        nn.init.xavier_uniform_(self.region_proj.weight)
        nn.init.xavier_uniform_(self.token_proj.weight)
        for layer in self.fuse_mlp:
            if isinstance(layer, Linear):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.constant_(layer.bias, 0)

    def forward(self, region_feats, token_feats, token_mask=None, token_prior=None):
        """
        Args:
            region_feats: [B, N, C]
            token_feats:  [B, L, C]
            token_mask:   [B, L], True means padding.
            token_prior:  [B, N, L], optional detached prior over tokens.
        """
        region = self.region_norm(self.region_proj(region_feats))
        token = self.token_norm(self.token_proj(token_feats))

        attn_logits = torch.einsum("bnc,blc->bnl", region, token) * self.scale
        if token_prior is not None:
            attn_logits = attn_logits + token_prior.to(attn_logits).clamp(min=1e-6).log()
        attn_logits = attn_logits.masked_fill(token_mask[:, None, :], -1e4)

        attn = attn_logits.softmax(dim=-1)
        attended_text = torch.einsum("bnl,blc->bnc", attn, token)
        fused = torch.cat(
            [
                region,
                attended_text,
                region * attended_text,
                torch.abs(region - attended_text),
            ],
            dim=-1,
        )
        return self.fuse_mlp(fused).squeeze(-1)


@TRANSFORMER_DECODER_REGISTRY.register()
class MultiScaleMaskedReferringDecoder(nn.Module):

    _version = 2

    @configurable
    def __init__(
        self,
        in_channels,
        mask_classification=True,
        *,
        num_classes: int,
        hidden_dim: int,
        num_queries: int,
        nheads: int,
        dim_feedforward: int,
        pre_norm: bool,
        mask_dim: int,
        enforce_input_project: bool,
    ):
        super().__init__()

        assert mask_classification, "Only support mask classification model"
        self.mask_classification = mask_classification

        # positional encoding
        N_steps = hidden_dim // 2
        self.pe_layer = PositionEmbeddingSine(N_steps, normalize=True)
        
        # define Transformer decoder here
        self.num_heads = nheads
        self.num_decoder_rounds = 3
        self.num_feature_levels = 3
        self.query_self_attn_layers = nn.ModuleList()
        self.visual_cross_attn_layers = nn.ModuleList()
        self.ffn_layers = nn.ModuleList()
        self.query_visual_self_attn_layers = nn.ModuleList()
        self.query_visual_ffn_layers = nn.ModuleList()

        for _ in range(self.num_decoder_rounds):
            self.query_self_attn_layers.append(
                nn.ModuleList(
                    [
                        SelfAttentionLayer(
                            d_model=hidden_dim,
                            nhead=nheads,
                            dropout=0.0,
                            normalize_before=pre_norm,
                        )
                        for _ in range(self.num_feature_levels)
                    ]
                )
            )

            self.visual_cross_attn_layers.append(
                nn.ModuleList(
                    [
                        CrossAttentionLayer(
                            d_model=hidden_dim,
                            nhead=nheads,
                            dropout=0.0,
                            normalize_before=pre_norm,
                        )
                        for _ in range(self.num_feature_levels)
                    ]
                )
            )

            self.ffn_layers.append(
                nn.ModuleList(
                    [
                        FFNLayer(
                            d_model=hidden_dim,
                            dim_feedforward=dim_feedforward,
                            dropout=0.0,
                            normalize_before=pre_norm,
                        )
                        for _ in range(self.num_feature_levels)
                    ]
                )
            )

        for _ in range(self.num_decoder_rounds - 1):
            self.query_visual_self_attn_layers.append(
                SelfAttentionLayer(
                    d_model=hidden_dim,
                    nhead=nheads,
                    dropout=0.0,
                    normalize_before=pre_norm,
                )
            )
            self.query_visual_ffn_layers.append(
                FFNLayer(
                    d_model=hidden_dim,
                    dim_feedforward=dim_feedforward,
                    dropout=0.0,
                    normalize_before=pre_norm,
                )
            )

        self.decoder_norm = nn.LayerNorm(hidden_dim)

        self.num_queries = num_queries
        self.query_content = nn.Embedding(num_queries, hidden_dim)
        self.query_pos = nn.Embedding(num_queries, hidden_dim)
        
        self.lang_proj = Linear(768, hidden_dim, False)
        self.initial_query_lang_att = _build_text_cross_attention(
            d_model=hidden_dim,
            nhead=nheads,
            dropout=0.0,
            normalize_before=pre_norm,
        )
        self.query_lang_att_layers = nn.ModuleList(
            [
                _build_text_cross_attention(
                    d_model=hidden_dim,
                    nhead=nheads,
                    dropout=0.0,
                    normalize_before=pre_norm,
                )
                for _ in range(self.num_decoder_rounds)
            ]
        )

        self.level_embed = nn.Embedding(self.num_feature_levels, hidden_dim)
        self.input_proj = nn.ModuleList()
        for _ in range(self.num_feature_levels):
            if in_channels != hidden_dim or enforce_input_project:
                self.input_proj.append(Conv2d(in_channels, hidden_dim, kernel_size=1))
                weight_init.c2_xavier_fill(self.input_proj[-1])
            else:
                self.input_proj.append(nn.Sequential())
        nn.init.xavier_uniform_(self.lang_proj.weight)

        # prediction heads
        self.mask_embed = MLP(hidden_dim, hidden_dim, mask_dim, 3)
        self.verification_head = InstanceTextVerificationHead(hidden_dim)

    @classmethod
    def from_config(cls, cfg, in_channels, mask_classification):
        ret = {}
        ret["in_channels"] = in_channels
        ret["mask_classification"] = mask_classification
        
        ret["num_classes"] = 1
        ret["hidden_dim"] = cfg.MODEL.MASK_FORMER.HIDDEN_DIM
        ret["num_queries"] = cfg.MODEL.MASK_FORMER.NUM_OBJECT_QUERIES
        ret["nheads"] = cfg.MODEL.MASK_FORMER.NHEADS
        ret["dim_feedforward"] = cfg.MODEL.MASK_FORMER.DIM_FEEDFORWARD
        ret["pre_norm"] = cfg.MODEL.MASK_FORMER.PRE_NORM
        ret["enforce_input_project"] = cfg.MODEL.MASK_FORMER.ENFORCE_INPUT_PROJ

        ret["mask_dim"] = cfg.MODEL.SEM_SEG_HEAD.MASK_DIM

        return ret

    def forward(self, x, mask_features, lang_feat, lang_mask):
        src = []
        pos = []
        size_list = []

        for i in range(self.num_feature_levels):
            size_list.append(x[i].shape[-2:])
            pos.append(self.pe_layer(x[i], None).flatten(2))
            src.append(self.input_proj[i](x[i]).flatten(2) + self.level_embed.weight[i][None, :, None])

            # flatten NxCxHxW to HWxNxC
            pos[-1] = pos[-1].permute(2, 0, 1)
            src[-1] = src[-1].permute(2, 0, 1)

        _, bs, _ = src[0].shape

        # QxNxC
        query_pos = self.query_pos.weight.unsqueeze(1).repeat(1, bs, 1)
        query_content = self.query_content.weight.unsqueeze(1).repeat(1, bs, 1)

        # Inject language prior before the first mask-guided prediction.
        lang_padding_mask = ~lang_mask.squeeze(-1).bool()
        lang_memory = self.lang_proj(lang_feat.permute(2, 0, 1))
        query_content, _ = self.initial_query_lang_att(
            query_content,
            lang_memory,
            memory_key_padding_mask=lang_padding_mask,
            query_pos=query_pos,
        )

        # ReLA is applied multiple times for perfromance
        for decoder_round in range(self.num_decoder_rounds):
            query_content, lang_attn_weights = self.query_lang_att_layers[decoder_round](
                query_content,
                lang_memory,
                memory_key_padding_mask=lang_padding_mask,
                query_pos=query_pos,
            )
            # The last column belongs to the synthetic null K/V slot. Exclude it
            # before using the map as a prior over actual language tokens.
            lang_attn_weights = _drop_null_attention(lang_attn_weights)
            query_mask, attn_mask = self.forward_mask_heads(
                query_content, mask_features, attn_mask_target_size=size_list[0])

            for level_index in range(self.num_feature_levels):
                next_level_index = (level_index + 1) % self.num_feature_levels
                attn_mask[torch.where(attn_mask.sum(-1) == attn_mask.shape[-1])] = False

                # cross-attention of regions and vision features
                query_content, _ = self.visual_cross_attn_layers[decoder_round][level_index](
                    query_content, src[level_index],
                    memory_mask=attn_mask,
                    memory_key_padding_mask=None,
                    pos=pos[level_index], query_pos=query_pos
                )

                # RLA vision attention
                # self attention itself has a skip connection
                query_content = self.query_self_attn_layers[decoder_round][level_index](
                    query_content, tgt_mask=None,
                    tgt_key_padding_mask=None,
                    query_pos=query_pos
                )

                # Postprocessing
                query_content = self.ffn_layers[decoder_round][level_index](query_content)

                query_mask, attn_mask = self.forward_mask_heads(
                    query_content, mask_features, attn_mask_target_size=size_list[next_level_index])

            if decoder_round < self.num_decoder_rounds - 1:
                query_visual_feat = self.pool_visual_features(query_mask, mask_features).to(query_content)
                query_content = self.query_visual_self_attn_layers[decoder_round](
                    query_content,
                    query_pos=query_visual_feat.transpose(0, 1),
                )
                query_content = self.query_visual_ffn_layers[decoder_round](query_content)

        with torch.cuda.amp.autocast(enabled=False):
            mask_weight = query_mask.detach().float().sigmoid()
            area = mask_weight.sum(dim=[-1, -2]).clamp(min=1.0).unsqueeze(-1)
            query_region = torch.einsum(
                "bqhw,bchw->bqc",
                mask_weight,
                mask_features.float(),
            ) / area
        token_lang = lang_memory.permute(1, 0, 2)

        query_gate_logits = self.verification_head(
            query_region,
            token_lang,
            token_mask=lang_padding_mask,
            token_prior=lang_attn_weights.detach(),
        )
        with torch.cuda.amp.autocast(enabled=False):
            gate = query_gate_logits.float().sigmoid()
            query_prob = query_mask.float().sigmoid()
            effective_p = query_prob * gate[..., None, None]
            effective_p = effective_p.clamp(min=0.0, max=1.0 - 1e-4)
            log_complement = torch.log1p(-effective_p)
            final_probs = -torch.expm1(log_complement.sum(dim=1, keepdim=True))
            final_probs = final_probs.clamp(min=0.0, max=1.0)

        out = {
            'query_masks': query_mask,
            'final_masks': final_probs,
            'query_gate_logits': query_gate_logits,
            'mask_features': mask_features,
            'token_feats': token_lang,
            'token_padding_mask': lang_padding_mask,
        }
        return out

    def pool_visual_features(self, query_mask, mask_features):
        mask_weight = query_mask.float().sigmoid()
        area = mask_weight.sum(dim=[-1, -2]).clamp(min=1.0).unsqueeze(-1)
        query_visual_feat = torch.einsum(
            "bqhw,bchw->bqc",
            mask_weight,
            mask_features.float(),
        ) / area

        return query_visual_feat

    def forward_mask_heads(self, query_content, mask_features, attn_mask_target_size):
        region_features = self.decoder_norm(query_content)
        region_features = region_features.transpose(0, 1)

        region_embed = self.mask_embed(region_features)
        query_mask = torch.einsum("bqc,bchw->bqhw", region_embed, mask_features)

        attn_mask = F.interpolate(query_mask, size=attn_mask_target_size, mode="bilinear", align_corners=False)
        attn_mask = (attn_mask.sigmoid().flatten(2).unsqueeze(1).repeat(1, self.num_heads, 1, 1).flatten(0, 1) < 0.5).bool()
        attn_mask = attn_mask.detach()

        return query_mask, attn_mask
