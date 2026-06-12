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

        nn.init.xavier_uniform_(self.region_proj.weight)
        nn.init.xavier_uniform_(self.token_proj.weight)
        for layer in self.fuse_mlp:
            if isinstance(layer, Linear):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.constant_(layer.bias, 0)

    def forward(self, region_feats, text_feats):
        """
        Args:
            region_feats: [B, N, C]
            text_feats:   [B, N, C]
        """
        region = self.region_norm(self.region_proj(region_feats))
        text = self.token_norm(self.token_proj(text_feats))
        fused = torch.cat(
            [
                region,
                text,
                region * text,
                torch.abs(region - text),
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

        self.decoder_norm = nn.LayerNorm(hidden_dim)

        self.num_queries = num_queries
        self.query_content = nn.Embedding(num_queries, hidden_dim)
        self.query_pos = nn.Embedding(num_queries, hidden_dim)
        
        self.lang_proj = Linear(768, hidden_dim, False)
        self.query_lang_att_layers = nn.ModuleList(
            [
                CrossAttentionLayer(
                    d_model=hidden_dim,
                    nhead=nheads,
                    dropout=0.0,
                    normalize_before=pre_norm,
                )
                for _ in range(self.num_decoder_rounds)
            ]
        )
        self.query_text_self_attn_layers = nn.ModuleList(
            [
                SelfAttentionLayer(
                    d_model=hidden_dim,
                    nhead=nheads,
                    dropout=0.0,
                    normalize_before=pre_norm,
                )
                for _ in range(self.num_decoder_rounds)
            ]
        )
        self.query_text_ffn_layers = nn.ModuleList(
            [
                FFNLayer(
                    d_model=hidden_dim,
                    dim_feedforward=dim_feedforward,
                    dropout=0.0,
                    normalize_before=pre_norm,
                )
                for _ in range(self.num_decoder_rounds)
            ]
        )
        self.query_visual_self_attn_layers = nn.ModuleList(
            [
                SelfAttentionLayer(
                    d_model=hidden_dim,
                    nhead=nheads,
                    dropout=0.0,
                    normalize_before=pre_norm,
                )
                for _ in range(self.num_decoder_rounds - 1)
            ]
        )
        self.query_visual_ffn_layers = nn.ModuleList(
            [
                FFNLayer(
                    d_model=hidden_dim,
                    dim_feedforward=dim_feedforward,
                    dropout=0.0,
                    normalize_before=pre_norm,
                )
                for _ in range(self.num_decoder_rounds - 1)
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
        self.text_norm = nn.LayerNorm(hidden_dim)
        self.query_text_embed = MLP(hidden_dim, hidden_dim, hidden_dim, 3)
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

        lang_padding_mask = ~lang_mask.squeeze(-1).bool()
        content_padding_mask = self.get_content_padding_mask(lang_padding_mask)
        proj_lang_feat = self.lang_proj(lang_feat.permute(2, 0, 1))
        proj_lang_content = proj_lang_feat.permute(1, 0, 2)

        # ReLA is applied multiple times for perfromance
        for decoder_round in range(self.num_decoder_rounds):
            query_content, _ = self.query_lang_att_layers[decoder_round](
                query_content,
                proj_lang_feat,
                memory_key_padding_mask=lang_padding_mask,
                query_pos=query_pos,
            )
            query_text_logits = self.forward_text_heads(query_content, proj_lang_content, content_padding_mask)
            query_text_feat = self.pool_semantic_features(query_text_logits, proj_lang_content)
            query_content = self.query_text_self_attn_layers[decoder_round](
                query_content,
                query_pos=query_text_feat.transpose(0, 1),
            )
            query_content = self.query_text_ffn_layers[decoder_round](query_content)
            query_mask, attn_mask = self.forward_mask_heads(query_content, mask_features, attn_mask_target_size=size_list[0])

            for level_index in range(self.num_feature_levels):
                next_level_index = (level_index + 1) % self.num_feature_levels
                attn_mask[torch.where(attn_mask.sum(-1) == attn_mask.shape[-1])] = False

                # cross-attention of regions and vision features
                query_content, _ = self.visual_cross_attn_layers[decoder_round][level_index](
                    query_content, src[level_index],
                    memory_mask=attn_mask,
                    pos=pos[level_index], query_pos=query_pos
                )
                query_content = self.query_self_attn_layers[decoder_round][level_index](
                    query_content,
                    query_pos=query_pos,
                )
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

        query_text_logits = self.forward_text_heads(query_content, proj_lang_content, content_padding_mask)
        query_text_feat = self.pool_semantic_features(query_text_logits, proj_lang_content)
        query_region = self.pool_visual_features(query_mask, mask_features)

        query_gate_logits = self.verification_head(
            query_region,
            query_text_feat,
        )
        out = {
            'query_masks': query_mask,
            'query_gate_logits': query_gate_logits,
            'query_text_logits': query_text_logits,
            'query_text_feats': query_text_feat,
            'mask_features': mask_features,
            'lang_content': proj_lang_content,
            'content_padding_mask': content_padding_mask,
        }
        return out

    def get_content_padding_mask(self, lang_padding_mask):
        content_padding_mask = lang_padding_mask.clone()
        content_padding_mask[:, 0] = True
        sep_idx = (~lang_padding_mask).long().sum(dim=1).sub(1).clamp(min=0)
        content_padding_mask.scatter_(1, sep_idx[:, None], True)
        return content_padding_mask

    def forward_mask_heads(self, query_content, mask_features, attn_mask_target_size):
        region_features = self.decoder_norm(query_content)
        region_features = region_features.transpose(0, 1)

        region_embed = self.mask_embed(region_features)
        query_mask = torch.einsum("bqc,bchw->bqhw", region_embed, mask_features)

        attn_mask = F.interpolate(query_mask, size=attn_mask_target_size, mode="bilinear", align_corners=False)
        attn_mask = (attn_mask.sigmoid().flatten(2).unsqueeze(1).repeat(1, self.num_heads, 1, 1).flatten(0, 1) < 0.5).bool()
        attn_mask = attn_mask.detach()

        return query_mask, attn_mask

    def forward_text_heads(self, query_content, proj_lang_content, token_padding_mask):
        region_features = self.text_norm(query_content)
        region_features = region_features.transpose(0, 1)

        query_text_embed = self.query_text_embed(region_features)
        query_text_logits = torch.einsum("bqc,blc->bql", query_text_embed, proj_lang_content)
        query_text_logits = query_text_logits.masked_fill(token_padding_mask[:, None, :], -1e4)

        return query_text_logits

    def pool_semantic_features(self, query_text_logits, proj_lang_content):
        query_text_weight = query_text_logits.float().softmax(dim=-1).to(proj_lang_content)
        query_text_feat = torch.einsum("bql,blc->bqc", query_text_weight, proj_lang_content)

        return query_text_feat

    def pool_visual_features(self, query_mask, mask_features):
        with torch.cuda.amp.autocast(enabled=False):
            mask_weight = query_mask.float().sigmoid()
            area = mask_weight.sum(dim=[-1, -2]).clamp(min=1.0).unsqueeze(-1)
            query_region = torch.einsum("bqhw,bchw->bqc", mask_weight, mask_features.float() ) / area
        return query_region
