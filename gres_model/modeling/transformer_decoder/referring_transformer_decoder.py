import math

import fvcore.nn.weight_init as weight_init
import torch
from torch import nn
from torch.nn import functional as F

from detectron2.config import configurable
from detectron2.layers import Conv2d, Linear
from detectron2.utils.registry import Registry

from .layer import CrossAttentionLayer, FFNLayer, HardGumbelCrossAttentionLayer, MLP, SelfAttentionLayer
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
                        HardGumbelCrossAttentionLayer(hidden_dim)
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
        self.route_mlp = MLP(
            self.num_feature_levels * hidden_dim,
            self.num_feature_levels * hidden_dim,
            self.num_feature_levels * hidden_dim,
            2,
        )
        self.final_norm = nn.LayerNorm(hidden_dim)
        self.final_mask_embed = MLP(hidden_dim, hidden_dim, mask_dim, 3)
        self.region_visual_head = nn.Sequential(
            nn.LayerNorm(mask_dim),
            nn.Linear(mask_dim, hidden_dim, bias=False),
        )
        self.sentence_text_head = nn.Sequential(
            nn.LayerNorm(768),
            nn.Linear(768, hidden_dim, bias=False),
        )
        self.region_text_logit_scale = nn.Parameter(torch.tensor(math.log(10.0)))
        self.region_text_logit_bias = nn.Parameter(torch.tensor(0.0))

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

    def forward(self, x, mask_features, lang_feat, lang_mask, lang_pooler_output, targets):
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

        query_feats = []
        query_masks_list = []
        query_assign_list = []
        self_attn_mask = torch.zeros(self.num_queries, self.num_queries, dtype=torch.bool, device=src[0].device)
        self_attn_mask[1:, 0] = True



        ##################################################################################

        # QxNxC
        query_pos = self.query_pos.weight.unsqueeze(1).repeat(1, bs, 1)
        query_content = self.query_content.weight.unsqueeze(1).repeat(1, bs, 1)

        lang_padding_mask = ~lang_mask.squeeze(-1).bool()
        proj_lang_feat = self.lang_proj(lang_feat.permute(0, 2, 1))
        
        query_content, _ = self.query_lang_att_layer(
            query_content,
            proj_lang_feat.permute(1, 0, 2),
            memory_key_padding_mask=lang_padding_mask,
            query_pos=query_pos,
        )

        ##################################################################################

        for level_index in range(self.num_feature_levels):
            for decoder_round in range(self.num_decoder_rounds):
                # cross-attention of regions and vision features

                query_content, query_assign = self.visual_cross_attn_layers[decoder_round][level_index](
                    query_content, src[level_index],
                    pos=pos[level_index], query_pos=query_pos
                )

                query_content = self.query_self_attn_layers[decoder_round][level_index](
                    query_content,
                    tgt_mask=self_attn_mask,
                    query_pos=query_pos,
                )

                query_content = self.ffn_layers[decoder_round][level_index](query_content)

            query_feats.append(query_content)
            query_assign_list.append( query_assign.reshape(bs, self.num_queries, *size_list[level_index]) )
            query_masks_list.append( self.forward_mask_heads(query_content, src[level_index], size_list[level_index], level_index,) )


        ##################################################################################


        qs = torch.stack([query_feat.transpose(0, 1) for query_feat in query_feats], dim=2)
        route_logits = self.route_mlp( qs.flatten(2) ).reshape(bs, self.num_queries, self.num_feature_levels, -1)
        route_weights = route_logits.softmax(dim=2)
        q_fused = self.final_norm((route_weights * qs).sum(dim=2))
        final_mask_embed = self.final_mask_embed(q_fused)
        final_masks = torch.einsum("bqc,bchw->bqhw", final_mask_embed, mask_features)

        ##################################################################################

        hard_instance_masks = (final_masks[:, 1:].detach() > 0).to(mask_features.dtype)
        hard_instance_mask_areas = hard_instance_masks.sum(dim=(-1, -2), keepdim=True)
        pooled_mask_features = torch.einsum(
            "bchw,bqhw->bqc",
            mask_features,
            hard_instance_masks / (hard_instance_mask_areas + 1e-8),
        )
        pooled_mask_valid = hard_instance_mask_areas.squeeze(-1).squeeze(-1) > 0

        ##################################################################################

        region_visual_embeddings = F.normalize(
            self.region_visual_head(pooled_mask_features),
            dim=-1,
        )
        sentence_text_embedding = F.normalize(
            self.sentence_text_head(lang_pooler_output),
            dim=-1,
        )
        region_text_similarity = torch.einsum(
            "bqc,bc->bq",
            region_visual_embeddings,
            sentence_text_embedding,
        )
        region_relevance_logits = (
            self.region_text_logit_scale.exp() * region_text_similarity
            + self.region_text_logit_bias
        )

        if self.training:
            annotated_region_relevance_logits = []
            annotated_region_relevance_targets = []
            for batch_index, target in enumerate(targets):
                gt_masks = target['masks']
                candidate_masks = target['candidate_masks']
                annotated_masks = torch.cat([gt_masks, candidate_masks], dim=0)
                pooled_masks = F.adaptive_max_pool2d(
                    annotated_masks.unsqueeze(1).float(),
                    mask_features.shape[-2:],
                ).squeeze(1)
                mask_areas = pooled_masks.sum(dim=(-1, -2), keepdim=True)
                pooled_features = torch.einsum(
                    'chw,nhw->nc',
                    mask_features[batch_index],
                    pooled_masks / mask_areas,
                )
                visual_embeddings = F.normalize(
                    self.region_visual_head(pooled_features),
                    dim=-1,
                )
                similarities = torch.einsum(
                    'nc,c->n',
                    visual_embeddings,
                    sentence_text_embedding[batch_index],
                )
                annotated_region_relevance_logits.append(
                    self.region_text_logit_scale.exp() * similarities
                    + self.region_text_logit_bias
                )
                annotated_region_relevance_targets.append(
                    torch.cat([
                        similarities.new_ones(gt_masks.shape[0]),
                        similarities.new_zeros(candidate_masks.shape[0]),
                    ])
                )

        ##################################################################################
        out = {
            'query_masks': final_masks,
            'aux_query_masks': query_masks_list,
            'query_assign': query_assign_list,
            'pooled_mask_valid': pooled_mask_valid,
            'region_relevance_logits': region_relevance_logits,
        }
        if self.training:
            out['annotated_region_relevance_logits'] = torch.cat(
                annotated_region_relevance_logits
            )
            out['annotated_region_relevance_targets'] = torch.cat(
                annotated_region_relevance_targets
            )
        return out

    def forward_mask_heads(self, query_content, visual_features, mask_size, head_index):
        region_features = self.decoder_norm[head_index](query_content).transpose(0, 1)
        region_embed = self.mask_embed[head_index](region_features)
        query_masks = torch.einsum("bqc,pbc->bqp", region_embed, visual_features)
        return query_masks.reshape(query_masks.shape[0], self.num_queries, *mask_size)
