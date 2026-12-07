import math
from typing import Tuple

import torch
from torch import nn
from torch.nn import functional as F

from transformers import BertModel

from detectron2.config import configurable
from detectron2.modeling import META_ARCH_REGISTRY, build_backbone, build_sem_seg_head
from detectron2.modeling.backbone import Backbone
from detectron2.structures import ImageList
from detectron2.utils.memory import retry_if_cuda_oom

from .modeling.criterion import ReferringCriterion
from .modeling.categories import COCO_TO_SUPERCLASS
from .modeling.category_spatial_head import CategorySpatialHead


@META_ARCH_REGISTRY.register()
class GRES(nn.Module):
    @configurable
    def __init__(
        self,
        *,
        backbone: Backbone,
        sem_seg_head: nn.Module,
        category_spatial_head: nn.Module,
        criterion: nn.Module,
        num_queries: int,
        object_mask_threshold: float,
        category_existence_threshold: float,
        target_threshold: float,
        size_divisibility: int,
        pixel_mean: Tuple[float],
        pixel_std: Tuple[float],
        lang_backbone: nn.Module,
        vis_on: bool,
        text_swap_on: bool,
        text_swap_prob: float,
    ):

        super().__init__()
        self.backbone = backbone
        self.sem_seg_head = sem_seg_head
        self.category_spatial_head = category_spatial_head
        self.criterion = criterion
        self.num_queries = num_queries
        self.object_mask_threshold = object_mask_threshold
        self.cate_exist_logit_threshold = math.log(category_existence_threshold / (1.0 - category_existence_threshold) )
        self.target_logit_threshold = math.log( target_threshold / (1.0 - target_threshold) )
        category_to_superclass = torch.full((max(COCO_TO_SUPERCLASS) + 1,), -1, dtype=torch.long)
        for category_id, superclass_id in COCO_TO_SUPERCLASS.items():
            category_to_superclass[category_id] = superclass_id
        self.register_buffer("category_to_superclass", category_to_superclass, False)
        self.size_divisibility = size_divisibility
        self.register_buffer("pixel_mean", torch.Tensor(pixel_mean).view(-1, 1, 1), False)
        self.register_buffer("pixel_std", torch.Tensor(pixel_std).view(-1, 1, 1), False)

        # language backbone
        self.text_encoder = lang_backbone
        self.vis_on = vis_on
        self.text_swap_on = text_swap_on
        self.text_swap_prob = text_swap_prob

    @classmethod
    def from_config(cls, cfg):
        backbone = build_backbone(cfg)
        sem_seg_head = build_sem_seg_head(cfg, backbone.output_shape())

        text_encoder = BertModel.from_pretrained(cfg.REFERRING.BERT_TYPE)
        for parameter in text_encoder.pooler.parameters():
            parameter.requires_grad = False

        weight_dict = {
            "loss_category_dice": cfg.MODEL.MASK_FORMER.DICE_WEIGHT,
            "loss_category_bce": cfg.MODEL.MASK_FORMER.MASK_WEIGHT,
            "loss_aux_dice": cfg.MODEL.MASK_FORMER.AUX_DICE_WEIGHT,
            "loss_aux_bce": cfg.MODEL.MASK_FORMER.AUX_MASK_WEIGHT,
            "loss_category_existence": cfg.MODEL.MASK_FORMER.CATEGORY_EXISTENCE_WEIGHT,
            "loss_target": cfg.MODEL.MASK_FORMER.TARGET_WEIGHT,
            "loss_text_category": cfg.MODEL.MASK_FORMER.TEXT_CATEGORY_WEIGHT,
        }

        vis_on = cfg.MODEL.VIS_ON
        category_spatial_head = None
        if vis_on:
            weight_dict["loss_category_spatial_bce"]  = (cfg.MODEL.MASK_FORMER.CATEGORY_SPATIAL_BCE_WEIGHT)
            weight_dict["loss_category_spatial_dice"] = (cfg.MODEL.MASK_FORMER.CATEGORY_SPATIAL_DICE_WEIGHT)
            category_spatial_head = CategorySpatialHead(
                backbone.output_shape(),
                cfg.MODEL.MASK_FORMER.HIDDEN_DIM,
                cfg.MODEL.MASK_FORMER.NUM_OBJECT_QUERIES,
            )

        criterion = ReferringCriterion(weight_dict=weight_dict, vis_on=vis_on)

        return {
            "backbone": backbone,
            "sem_seg_head": sem_seg_head,
            "category_spatial_head": category_spatial_head,
            "criterion": criterion,
            "num_queries": cfg.MODEL.MASK_FORMER.NUM_OBJECT_QUERIES,
            "object_mask_threshold": cfg.MODEL.MASK_FORMER.TEST.OBJECT_MASK_THRESHOLD,
            "category_existence_threshold": cfg.MODEL.MASK_FORMER.TEST.CATEGORY_EXISTENCE_THRESHOLD,
            "target_threshold": cfg.MODEL.MASK_FORMER.TEST.TARGET_THRESHOLD,
            "size_divisibility": cfg.MODEL.MASK_FORMER.SIZE_DIVISIBILITY,
            "pixel_mean": cfg.MODEL.PIXEL_MEAN,
            "pixel_std": cfg.MODEL.PIXEL_STD,
            "lang_backbone": text_encoder,
            "vis_on": vis_on,
            "text_swap_on": cfg.REFERRING.TEXT_SWAP_ON,
            "text_swap_prob": cfg.REFERRING.TEXT_SWAP_PROB,
        }

    @property
    def device(self):
        return self.pixel_mean.device

    def forward(self, batched_inputs):

        images = [x["image"].to(self.device) for x in batched_inputs]
        images = [(x - self.pixel_mean) / self.pixel_std for x in images]
        images = ImageList.from_tensors(images, self.size_divisibility)

        lang_emb = [x['lang_tokens'].to(self.device) for x in batched_inputs]
        lang_emb = torch.cat(lang_emb, dim=0)

        lang_mask = [x['lang_mask'].to(self.device) for x in batched_inputs]
        lang_mask = torch.cat(lang_mask, dim=0)

        lang_emb, lang_mask, swapped, sources = self.swap_single_target_text(
            batched_inputs, lang_emb, lang_mask,
        )

        lang_output = self.text_encoder(lang_emb, attention_mask=lang_mask)
        lang_feat = lang_output.last_hidden_state

        lang_feat = lang_feat.permute(0, 2, 1)  # (B, 768, N_l) to make Conv1d happy
        lang_mask = lang_mask.unsqueeze(dim=-1)  # (batch, N_l, 1)

        features = self.backbone(images.tensor, lang_feat, lang_mask)
        category_spatial_logits = self.category_spatial_head(features) if self.vis_on else None
        outputs = self.sem_seg_head(features, lang_feat, lang_mask, category_spatial_logits)

        if self.training:

            if self.vis_on:
                outputs["category_spatial_logits"] = category_spatial_logits

            targets = self.prepare_targets(batched_inputs, images, swapped, sources)
            losses = self.criterion(outputs, targets)

            for k in losses:
                losses[k] *= self.criterion.weight_dict[k]
            return losses
        else:
            mask_pred_results = outputs["query_masks"]
            mask_pred_results = F.interpolate(
                mask_pred_results,
                size=(images.tensor.shape[-2], images.tensor.shape[-1]),
                mode="bilinear",
                align_corners=False,
            )

            category_existence_results = outputs["category_existence_logits"]
            target_results = outputs["target_logits"]
            text_category_probs = outputs["text_category_logits"].float().sigmoid()

            del outputs

            processed_results = []
            for mask_pred_result, category_existence_result, target_result, category_probs, image_size in zip(
                mask_pred_results,
                category_existence_results,
                target_results,
                text_category_probs,
                images.image_sizes,
            ):
                processed_results.append({})
                r, nt = retry_if_cuda_oom(self.refer_inference)(
                    mask_pred_result[:, :image_size[0], :image_size[1]],
                    category_existence_result,
                    target_result,
                )
                processed_results[-1]["ref_seg"] = r
                processed_results[-1]["nt_label"] = nt
                processed_results[-1]["text_category_probs"] = category_probs
                processed_results[-1]["category_existence_probs"] = category_existence_result.float().sigmoid()

            return processed_results

    def swap_single_target_text(self, batched_inputs, lang_emb, lang_mask):
        swapped = [False] * len(batched_inputs)
        sources = list(range(len(batched_inputs)))
        if not self.training or not self.text_swap_on:
            return lang_emb, lang_mask, swapped, sources

        indices = [
            index
            for index, data in enumerate(batched_inputs)
            if not data["empty"] and len(data["instances"]) == 1
        ]
        if len(indices) < 2:
            return lang_emb, lang_mask, swapped, sources

        indices = torch.tensor(indices, dtype=torch.long, device=lang_emb.device)
        image_ids = torch.tensor(
            [batched_inputs[index]["image_id"] for index in indices.tolist()],
            dtype=torch.long,
            device=lang_emb.device,
        )
        source_mask = image_ids[:, None] != image_ids[None, :]
        selected_positions = torch.nonzero(
            (torch.rand(len(indices), device=lang_emb.device) < self.text_swap_prob)
            & source_mask.any(dim=1),
            as_tuple=False,
        ).flatten()
        if selected_positions.numel() == 0:
            return lang_emb, lang_mask, swapped, sources

        source_positions = torch.multinomial(
            source_mask[selected_positions].float(), 1,
        ).flatten()
        selected_indices = indices[selected_positions]
        source_indices = indices[source_positions]
        lang_emb[selected_indices] = lang_emb[source_indices].clone()
        lang_mask[selected_indices] = lang_mask[source_indices].clone()

        for index, source in zip(selected_indices.tolist(), source_indices.tolist()):
            swapped[index] = True
            sources[index] = source

        return lang_emb, lang_mask, swapped, sources

    def prepare_targets(self, batched_inputs, images, swapped, sources):
        h_pad, w_pad = images.tensor.shape[-2:]
        new_targets = []

        for index, data_per_image in enumerate(batched_inputs):
            targets_per_image = data_per_image['instances'].to(self.device)
            gt_masks = targets_per_image.gt_masks
            category_ids = targets_per_image.gt_classes
            if swapped[index]:
                gt_masks = gt_masks[:0]
                category_ids = category_ids[:0]
            superclass_ids = self.category_to_superclass[category_ids]

            class_masks = torch.zeros( (self.num_queries, h_pad, w_pad), dtype=torch.bool, device=self.device)
            for superclass_id in range(self.num_queries):
                class_masks[superclass_id, :gt_masks.shape[1], :gt_masks.shape[2]] = (gt_masks[superclass_ids == superclass_id].bool().any(dim=0))

            text_source = batched_inputs[sources[index]]
            target = {
                "masks": class_masks,
                "text_category_labels": text_source["text_category_labels"].to(self.device),
                "text_category_valid": text_source["text_category_valid"].to(self.device),
                "empty": torch.tensor(
                    data_per_image['empty'] or swapped[index],
                    dtype=torch.bool, device=self.device,
                ),
            }
            if self.vis_on:
                image_instances = data_per_image['image_instances'].to(self.device)
                image_gt_masks = image_instances.gt_masks
                image_superclass_ids = self.category_to_superclass[image_instances.gt_classes]
                spatial_masks = torch.zeros( (self.num_queries, h_pad, w_pad), dtype=torch.bool, device=self.device)
                for superclass_id in range(self.num_queries):
                    spatial_masks[
                        superclass_id,
                        :image_gt_masks.shape[1],
                        :image_gt_masks.shape[2],
                    ] = image_gt_masks[
                        image_superclass_ids == superclass_id
                    ].bool().any(dim=0)
                target["category_spatial_masks"] = spatial_masks
            new_targets.append(target)
        return new_targets

    def refer_inference(self, query_masks, category_existence_logits, target_logit):
        top_logits, top_indices = category_existence_logits.topk(3, dim=-1)
        category_present = torch.zeros_like(category_existence_logits, dtype=torch.bool)
        category_present.scatter_( 0, top_indices, top_logits >= self.cate_exist_logit_threshold )
        mask_pred = (
            (query_masks.sigmoid() > self.object_mask_threshold)
            & category_present[:, None, None]
        ).any(dim=0, keepdim=True).to(query_masks.dtype)
        target_score = target_logit - self.target_logit_threshold
        mask_pred = mask_pred * (target_score >= 0).to(mask_pred.dtype)
        nt_pred = torch.stack([target_score, torch.zeros_like(target_score)])
        return mask_pred, nt_pred
