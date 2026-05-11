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
        self.initial_query_lang_att = CrossAttentionLayer(
                    d_model=hidden_dim,
                    nhead=nheads,
                    dropout=0.0,
                    normalize_before=pre_norm,
                )
        self.early_query_lang_att_layers = nn.ModuleList(
            [
                CrossAttentionLayer(
                    d_model=hidden_dim,
                    nhead=nheads,
                    dropout=0.0,
                    normalize_before=pre_norm,
                )
                for _ in range(2)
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
        if self.mask_classification:
            self.minimap_embed = nn.Linear(hidden_dim, num_classes + 1)
        self.nt_embed = MLP(hidden_dim, hidden_dim, 2, 2) # nn.Linear(hidden_dim, num_classes + 1)
        self.mask_embed = MLP(hidden_dim, hidden_dim, mask_dim, 3)
        self.visual_proj = Linear(mask_dim, hidden_dim, False)
        self.semantic_proj = Linear(hidden_dim, hidden_dim, False)
        nn.init.xavier_uniform_(self.visual_proj.weight)
        nn.init.xavier_uniform_(self.semantic_proj.weight)

        # Temperature annealing for evidence bottleneck
        self.tau_max = 2.0
        self.tau_min = 0.1
        self.tau_warmup_steps = 5000
        self.register_buffer('_step', torch.zeros(1, dtype=torch.long), persistent=False)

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

    def _get_tau(self):
        """Compute current bottleneck temperature with linear annealing."""
        progress = min(1.0, self._step.item() / max(1, self.tau_warmup_steps))
        return self.tau_max - (self.tau_max - self.tau_min) * progress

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

        query_semantic_feat = None
        attn_early = None

        # Query masks are used only to build the mask-guided attention mask inside the decoder.
        region_features, region_embed, query_mask, attn_mask = self.forward_mask_heads(
            query_content, mask_features, attn_mask_target_size=size_list[0])

        # ReLA is applied multiple times for perfromance
        for decoder_round in range(self.num_decoder_rounds):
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

                if decoder_round == 0 and level_index < 2:
                    query_content, attn_early = self.early_query_lang_att_layers[level_index](
                        query_content,
                        lang_memory,
                        memory_key_padding_mask=lang_padding_mask,
                        query_pos=query_pos,
                    )
                    if level_index == 1:
                        query_semantic_feat = torch.bmm(
                            attn_early,
                            lang_memory.transpose(0, 1),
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

                region_features, region_embed, query_mask, attn_mask = self.forward_mask_heads(
                    query_content, mask_features, attn_mask_target_size=size_list[next_level_index])

        # ---- Token-Level Evidence Bottleneck ----
        # Step 1: Pool visual features per query
        mask_weights = query_mask.sigmoid().flatten(2)
        mask_weights = mask_weights / mask_weights.sum(dim=-1, keepdim=True).clamp(min=1e-6)
        query_visual_feat = torch.bmm(mask_weights, mask_features.flatten(2).transpose(1, 2))

        # Step 2: Token-level cosine similarity  [B, Q, L]
        v_proj = F.normalize(self.visual_proj(query_visual_feat), dim=-1)       # [B, Q, D]
        l_proj = F.normalize(self.semantic_proj(lang_memory.transpose(0, 1)), dim=-1)  # [B, L, D]
        evidence = torch.bmm(v_proj, l_proj.transpose(1, 2))                   # [B, Q, L]

        # Step 3: Mask out padding tokens (set to high evidence so they don't trigger bottleneck)
        evidence = evidence.masked_fill(lang_padding_mask.unsqueeze(1), 1.0)

        # Step 4: Attention-weighted smooth-min (bottleneck)
        tau = self._get_tau()
        if self.training:
            self._step += 1
        attn_w = attn_early.clamp(min=1e-6)              # [B, Q, L]
        neg_ev_tau = -evidence / tau                      # [B, Q, L]
        neg_ev_max = neg_ev_tau.max(dim=-1, keepdim=True).values  # for numerical stability
        weighted_exp = attn_w * torch.exp(neg_ev_tau - neg_ev_max)
        log_wsum = torch.log(weighted_exp.sum(dim=-1).clamp(min=1e-8))
        query_vs_sim = -tau * (log_wsum + neg_ev_max.squeeze(-1))  # [B, Q]

        # Step 5: Fuse masks
        query_vs_weight = query_vs_sim.sigmoid()
        final_mask = torch.einsum("bq,bqhw->bhw", query_vs_weight, query_mask).unsqueeze(1)

        outputs_minimap = self.minimap_embed(region_features)
        nt_label = self.nt_embed(region_features)
        nt_label = nt_label.mean(dim=1) # Global average pooling

        out = {
            'pred_logits': outputs_minimap,
            'final_masks': final_mask,
            'query_masks': query_mask,
            'nt_label': nt_label,
            'query_semantic_feat': query_semantic_feat,
            'query_visual_feat': query_visual_feat,
            'query_vs_sim': query_vs_sim,
        }
        return out

    def forward_mask_heads(self, query_content, mask_features, attn_mask_target_size):
        region_features = self.decoder_norm(query_content)
        region_features = region_features.transpose(0, 1)


        region_embed = self.mask_embed(region_features)
        # F_region * F_mask -> all masks
        # Note: here we used region feature after RLA for mask prediction
        #       this can greatly enhance the training stability
        query_mask = torch.einsum("bqc,bchw->bqhw", region_embed, mask_features)

        attn_mask = F.interpolate(query_mask, size=attn_mask_target_size, mode="bilinear", align_corners=False)
        attn_mask = (attn_mask.sigmoid().flatten(2).unsqueeze(1).repeat(1, self.num_heads, 1, 1).flatten(0, 1) < 0.5).bool()
        attn_mask = attn_mask.detach()

        return region_features, region_embed, query_mask, attn_mask
