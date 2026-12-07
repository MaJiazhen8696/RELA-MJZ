import fvcore.nn.weight_init as weight_init
import torch
from torch import nn
from torch.nn import functional as F

from detectron2.config import configurable
from detectron2.layers import Conv2d, Linear
from detectron2.utils.registry import Registry

from ..categories import SUPERCLASS_NAMES
from .layer import CrossAttentionLayer, FFNLayer, MLP, SelfAttentionLayer
from .position_encoding import PositionEmbeddingSine
from .text_visual_interaction import TextVisualInteraction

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
        masked_attention: bool,
        text_visual_on: bool,
        text_visual_dim: int,
        vis_on: bool,
    ):
        super().__init__()

        assert mask_classification, "Only support mask classification model"
        self.mask_classification = mask_classification
        self.masked_attention = masked_attention
        self.text_visual_on = text_visual_on
        self.vis_on = vis_on
        self.num_heads = nheads

        # positional encoding
        N_steps = hidden_dim // 2
        self.pe_layer = PositionEmbeddingSine(N_steps, normalize=True)
        
        # define Transformer decoder here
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

        self.decoder_norm = nn.ModuleList(
            [nn.LayerNorm(hidden_dim) for _ in range(self.num_feature_levels)]
        )
        self.mask_cross_attn_layers = nn.ModuleList(
            [
                CrossAttentionLayer(
                    d_model=hidden_dim,
                    nhead=nheads,
                    dropout=0.0,
                    normalize_before=pre_norm,
                )
                for _ in range(self.num_feature_levels)
            ]
        ) if vis_on else None

        self.num_queries = num_queries
        self.query_content = nn.Embedding(num_queries, hidden_dim)
        self.query_pos = nn.Embedding(num_queries, hidden_dim)
        
        self.lang_proj = Linear(768, hidden_dim, False)
        self.query_lang_att_layer = CrossAttentionLayer(
            d_model=hidden_dim,
            nhead=nheads,
            dropout=0.0,
            normalize_before=pre_norm,
        )
        self.text_visual = TextVisualInteraction(hidden_dim, text_visual_dim) if text_visual_on else None

        self.level_embed = nn.Embedding(self.num_feature_levels, hidden_dim)
        self.input_proj = nn.ModuleList()
        for _ in range(self.num_feature_levels):
            if in_channels != hidden_dim or enforce_input_project:
                self.input_proj.append(Conv2d(in_channels, hidden_dim, kernel_size=1))
                weight_init.c2_xavier_fill(self.input_proj[-1])
            else:
                self.input_proj.append(nn.Sequential())
        nn.init.xavier_uniform_(self.lang_proj.weight)

        self.mask_embed = nn.ModuleList(
            [
                MLP(hidden_dim, hidden_dim, hidden_dim, 3)
                for _ in range(self.num_feature_levels)
            ]
        )
        self.final_norm = nn.LayerNorm(hidden_dim)
        self.final_mask_embed = MLP(hidden_dim, hidden_dim, mask_dim, 3)
        self.exist_proj = nn.Linear(mask_dim, hidden_dim)

        self.logit_log_scale = nn.Parameter(torch.zeros(num_queries))
        self.logit_bias = nn.Parameter(torch.zeros(num_queries))
        self.exist_head = nn.Sequential(
            nn.Linear(hidden_dim + 1, 128),
            nn.GELU(),
            nn.Linear(128, 1),
        )
        self.target_proj = nn.Linear(mask_dim, hidden_dim)
        self.target_head = nn.Sequential(
            nn.Linear(2 * hidden_dim, 128),
            nn.GELU(),
            nn.Linear(128, 1),
        )
        
        self.text_category_head = nn.Sequential(
            nn.Linear(self.lang_proj.in_features, 128),
            nn.GELU(),
            nn.Linear(128, num_queries),
        )

    @classmethod
    def from_config(cls, cfg, in_channels, mask_classification):
        ret = {}
        ret["in_channels"] = in_channels
        ret["mask_classification"] = mask_classification
        
        ret["num_classes"] = len(SUPERCLASS_NAMES)
        ret["hidden_dim"] = cfg.MODEL.MASK_FORMER.HIDDEN_DIM
        ret["num_queries"] = cfg.MODEL.MASK_FORMER.NUM_OBJECT_QUERIES
        ret["nheads"] = cfg.MODEL.MASK_FORMER.NHEADS
        ret["dim_feedforward"] = cfg.MODEL.MASK_FORMER.DIM_FEEDFORWARD
        ret["pre_norm"] = cfg.MODEL.MASK_FORMER.PRE_NORM
        ret["enforce_input_project"] = cfg.MODEL.MASK_FORMER.ENFORCE_INPUT_PROJ
        ret["mask_dim"] = cfg.MODEL.SEM_SEG_HEAD.MASK_DIM
        ret["masked_attention"] = cfg.MODEL.MASK_FORMER.MASKED_ATTENTION
        ret["text_visual_on"] = cfg.MODEL.MASK_FORMER.TEXT_VISUAL_ON
        ret["text_visual_dim"] = cfg.MODEL.SWIN.EMBED_DIM * 8
        ret["vis_on"] = cfg.MODEL.VIS_ON

        return ret

    def forward(self, x, mask_features, lang_feat, lang_mask, visual_feature, category_spatial_logits):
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

        query_masks_list = []



        ##################################################################################

        # QxNxC
        query_pos = self.query_pos.weight.unsqueeze(1).repeat(1, bs, 1)
        query_content = self.query_content.weight.unsqueeze(1).repeat(1, bs, 1)

        ##################################################################################
        
        text_category_logits = self.text_category_head(lang_feat[:, :, 0])

        lang_padding_mask = ~lang_mask.squeeze(-1).bool()
        proj_lang_feat = self.lang_proj(lang_feat.permute(0, 2, 1))

        if self.text_visual_on:
            src[0] = src[0] + self.text_visual(
                proj_lang_feat, lang_mask, visual_feature, pos[0],
            )

        ##################################################################################

        query_content, _ = self.query_lang_att_layer(
            query_content,
            proj_lang_feat.permute(1, 0, 2),
            memory_key_padding_mask=lang_padding_mask,
            query_pos=query_pos,
        )

        ##################################################################################

        for level_index in range(self.num_feature_levels):
            for decoder_round in range(self.num_decoder_rounds):
                memory_mask = None
                if self.masked_attention and (level_index > 0 or decoder_round > 0):
                    memory_mask = self.forward_attention_mask(
                        query_content, src[level_index], size_list[level_index], level_index,
                    )

                query_content, _ = self.visual_cross_attn_layers[decoder_round][level_index](
                    query_content, src[level_index],
                    memory_mask=memory_mask,
                    pos=pos[level_index], query_pos=query_pos,
                )



                query_content = self.query_self_attn_layers[decoder_round][level_index](
                    query_content,
                    query_pos=query_pos,
                )

                query_content = self.ffn_layers[decoder_round][level_index](query_content)







            query_masks = self.forward_mask_heads(query_content, src[level_index], size_list[level_index], level_index)
            query_masks_list.append(query_masks)

            if self.vis_on:
                spatial_logits = F.interpolate(
                    category_spatial_logits.detach(),
                    size=size_list[level_index],
                    mode="bilinear",
                    align_corners=False,
                )
                joint_bias = query_masks.detach().sigmoid() * spatial_logits.sigmoid()
                joint_bias = joint_bias.unsqueeze(1).expand(
                    -1, self.num_heads, -1, -1, -1,
                ).flatten(0, 1).flatten(2)
                query_content, _ = self.mask_cross_attn_layers[level_index](
                    query_content,
                    src[level_index],
                    memory_mask=joint_bias.to(query_content.dtype),
                    pos=pos[level_index],
                    query_pos=query_pos,
                )


        ##################################################################################


        final_query = self.final_norm(query_content.transpose(0, 1))
        final_mask_embed = self.final_mask_embed(final_query)
        final_masks = torch.einsum("bqc,bchw->bqhw", final_mask_embed, mask_features)

        ##################################################################################

        category_logits = text_category_logits.detach().float() * self.logit_log_scale.exp() + self.logit_bias
        exist_feat = self.exist_proj(final_mask_embed)
        exist_input = torch.cat(
            [
                exist_feat,
                category_logits.to(exist_feat.dtype).unsqueeze(-1),
            ],
            dim=-1,
        )
        exist_logits = self.exist_head(exist_input).squeeze(-1)

        target_feat = self.target_proj(final_mask_embed)
        
        top_logits, top_indices = exist_logits.detach().topk(3, dim=-1)
        top_feat = torch.gather( target_feat,1,top_indices.unsqueeze(-1).expand(-1, -1, target_feat.shape[-1]) )
        top_weights = top_logits.sigmoid().to(target_feat.dtype)
        query_feat = (top_feat * top_weights.unsqueeze(-1)).mean(dim=1)

        text_weights = lang_mask.to(proj_lang_feat.dtype)
        text_feat = (proj_lang_feat * text_weights).sum(dim=1) / text_weights.sum(dim=1)
        
        target_logits = self.target_head(torch.cat([query_feat, text_feat], dim=-1)).squeeze(-1)

        ##################################################################################
        out = {
            'query_masks': final_masks,
            'aux_query_masks': query_masks_list,
            'category_existence_logits': exist_logits,
            'target_logits': target_logits,
            'text_category_logits': text_category_logits,
        }
        return out

    def forward_attention_mask(self, query_content, visual_features, mask_size, head_index):
        query_masks = self.forward_mask_heads(
            query_content, visual_features, mask_size, head_index,
        ).detach()
        attention_mask = query_masks.sigmoid().flatten(2) < 0.5
        attention_mask = attention_mask & ~attention_mask.all(dim=-1, keepdim=True)
        return attention_mask.unsqueeze(1).expand(-1, self.num_heads, -1, -1).flatten(0, 1)

    def forward_mask_heads(self, query_content, visual_features, mask_size, head_index):
        region_features = self.decoder_norm[head_index](query_content).transpose(0, 1)
        region_embed = self.mask_embed[head_index](region_features)
        query_masks = torch.einsum("bqc,pbc->bqp", region_embed, visual_features)
        return query_masks.reshape(query_masks.shape[0], self.num_queries, *mask_size)
