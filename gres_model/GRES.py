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
        no_target_threshold: float,
        size_divisibility: int,
        pixel_mean: Tuple[float],
        pixel_std: Tuple[float],
        lang_backbone: nn.Module,
        single_target_text_swap_prob: float,
    ):

        super().__init__()
        self.backbone = backbone
        self.sem_seg_head = sem_seg_head
        self.category_spatial_head = category_spatial_head
        self.criterion = criterion
        self.num_queries = num_queries
        self.object_mask_threshold = object_mask_threshold
        self.cate_exist_logit_threshold = math.log(
            category_existence_threshold / (1.0 - category_existence_threshold)
        )
        self.no_target_logit_threshold = math.log(
            no_target_threshold / (1.0 - no_target_threshold)
        )
        category_to_superclass = torch.full((max(COCO_TO_SUPERCLASS) + 1,), -1, dtype=torch.long)
        for category_id, superclass_id in COCO_TO_SUPERCLASS.items():
            category_to_superclass[category_id] = superclass_id
        self.register_buffer("category_to_superclass", category_to_superclass, False)
        if size_divisibility < 0:
            # use backbone size_divisibility if not set
            size_divisibility = self.backbone.size_divisibility
        self.size_divisibility = size_divisibility
        self.register_buffer("pixel_mean", torch.Tensor(pixel_mean).view(-1, 1, 1), False)
        self.register_buffer("pixel_std", torch.Tensor(pixel_std).view(-1, 1, 1), False)

        # language backbone
        self.text_encoder = lang_backbone
        self.single_target_text_swap_prob = single_target_text_swap_prob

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
            "loss_no_target": cfg.MODEL.MASK_FORMER.NO_TARGET_WEIGHT,
            "loss_text_category": cfg.MODEL.MASK_FORMER.TEXT_CATEGORY_WEIGHT,
            "loss_category_spatial_bce": cfg.MODEL.MASK_FORMER.CATEGORY_SPATIAL_BCE_WEIGHT,
            "loss_category_spatial_dice": cfg.MODEL.MASK_FORMER.CATEGORY_SPATIAL_DICE_WEIGHT,
        }

        criterion = ReferringCriterion(weight_dict=weight_dict)

        return {
            "backbone": backbone,
            "sem_seg_head": sem_seg_head,
            "category_spatial_head": CategorySpatialHead(
                backbone.output_shape(),
                cfg.MODEL.MASK_FORMER.HIDDEN_DIM,
                cfg.MODEL.MASK_FORMER.NUM_OBJECT_QUERIES,
            ),
            "criterion": criterion,
            "num_queries": cfg.MODEL.MASK_FORMER.NUM_OBJECT_QUERIES,
            "object_mask_threshold": cfg.MODEL.MASK_FORMER.TEST.OBJECT_MASK_THRESHOLD,
            "category_existence_threshold": cfg.MODEL.MASK_FORMER.TEST.CATEGORY_EXISTENCE_THRESHOLD,
            "no_target_threshold": cfg.MODEL.MASK_FORMER.TEST.NO_TARGET_THRESHOLD,
            "size_divisibility": cfg.MODEL.MASK_FORMER.SIZE_DIVISIBILITY,
            "pixel_mean": cfg.MODEL.PIXEL_MEAN,
            "pixel_std": cfg.MODEL.PIXEL_STD,
            "lang_backbone": text_encoder,
            "single_target_text_swap_prob": cfg.REFERRING.SINGLE_TARGET_TEXT_SWAP_PROB,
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

        lang_emb, lang_mask, augmented_no_target = self._augment_single_target_text(
            batched_inputs, lang_emb, lang_mask,
        )

        lang_output = self.text_encoder(lang_emb, attention_mask=lang_mask)
        lang_feat = lang_output.last_hidden_state

        lang_feat = lang_feat.permute(0, 2, 1)  # (B, 768, N_l) to make Conv1d happy
        lang_mask = lang_mask.unsqueeze(dim=-1)  # (batch, N_l, 1)

        features = self.backbone(images.tensor, lang_feat, lang_mask)
        outputs = self.sem_seg_head(features, lang_feat, lang_mask)
        outputs["category_spatial_logits"] = self.category_spatial_head(features)

        if self.training:
            targets = self.prepare_targets(batched_inputs, images, augmented_no_target)
            losses = self.criterion(outputs, targets)

            for k in losses:
                losses[k] *= self.criterion.weight_dict[k]
            return losses
        else:
            mask_pred_results = outputs["query_masks"]
            # upsample masks
            mask_pred_results = F.interpolate(
                mask_pred_results,
                size=(images.tensor.shape[-2], images.tensor.shape[-1]),
                mode="bilinear",
                align_corners=False,
            )

            category_existence_results = outputs["category_existence_logits"]
            no_target_results = outputs["no_target_logits"]
            text_category_probs = outputs["text_category_logits"].float().sigmoid()
            category_spatial_results = outputs["category_spatial_logits"]

            del outputs

            processed_results = []
            for mask_pred_result, category_existence_result, no_target_result, category_probs, category_spatial_result, image_size in zip(
                mask_pred_results,
                category_existence_results,
                no_target_results,
                text_category_probs,
                category_spatial_results,
                images.image_sizes,
            ):
                processed_results.append({})
                r, nt = retry_if_cuda_oom(self.refer_inference)(
                    mask_pred_result[:, :image_size[0], :image_size[1]],
                    category_existence_result,
                    no_target_result,
                )
                processed_results[-1]["ref_seg"] = r
                processed_results[-1]["nt_label"] = nt
                processed_results[-1]["text_category_probs"] = category_probs
                processed_results[-1]["category_existence_probs"] = category_existence_result.float().sigmoid()
                processed_results[-1]["category_spatial_logits"] = category_spatial_result[
                    :, :math.ceil(image_size[0] / 8), :math.ceil(image_size[1] / 8)
                ]

            return processed_results

    def _augment_single_target_text(self, batched_inputs, lang_emb, lang_mask):
        augmented_no_target = [False] * len(batched_inputs)
        if not self.training or self.single_target_text_swap_prob == 0:
            return lang_emb, lang_mask, augmented_no_target

        single_target_indices = [
            index
            for index, data_per_image in enumerate(batched_inputs)
            if not data_per_image["empty"] and len(data_per_image["instances"]) == 1
        ]
        if len(single_target_indices) < 2:
            return lang_emb, lang_mask, augmented_no_target

        single_target_indices = torch.tensor(
            single_target_indices, dtype=torch.long, device=lang_emb.device,
        )
        selected_positions = torch.nonzero(
            torch.rand(len(single_target_indices), device=lang_emb.device)
            < self.single_target_text_swap_prob,
            as_tuple=False,
        ).flatten()
        donor_offsets = torch.randint(
            1, len(single_target_indices), (selected_positions.numel(),),
            device=lang_emb.device,
        )
        donor_positions = (selected_positions + donor_offsets) % len(single_target_indices)
        selected_indices = single_target_indices[selected_positions]
        donor_indices = single_target_indices[donor_positions]
        lang_emb[selected_indices] = lang_emb[donor_indices].clone()
        lang_mask[selected_indices] = lang_mask[donor_indices].clone()

        for index in selected_indices.tolist():
            augmented_no_target[index] = True

        return lang_emb, lang_mask, augmented_no_target

    def prepare_targets(self, batched_inputs, images, augmented_no_target):
        h_pad, w_pad = images.tensor.shape[-2:]
        new_targets = []

        for index, data_per_image in enumerate(batched_inputs):
            targets_per_image = data_per_image['instances'].to(self.device)
            image_instances = data_per_image['image_instances'].to(self.device)
            gt_masks = targets_per_image.gt_masks
            category_ids = targets_per_image.gt_classes
            image_gt_masks = image_instances.gt_masks
            image_category_ids = image_instances.gt_classes
            if augmented_no_target[index]:
                gt_masks = gt_masks[:0]
                category_ids = category_ids[:0]
            superclass_ids = self.category_to_superclass[category_ids]
            image_superclass_ids = self.category_to_superclass[image_category_ids]
            text_category_labels = torch.zeros(self.num_queries, device=self.device)
            text_category_labels[superclass_ids] = 1.0

            class_masks = torch.zeros(
                (self.num_queries, h_pad, w_pad), dtype=torch.bool, device=self.device,
            )
            for superclass_id in range(self.num_queries):
                class_masks[superclass_id, :gt_masks.shape[1], :gt_masks.shape[2]] = (
                    gt_masks[superclass_ids == superclass_id].bool().any(dim=0)
                )

            category_spatial_masks = torch.zeros(
                (self.num_queries, h_pad, w_pad), dtype=torch.bool, device=self.device,
            )
            for superclass_id in range(self.num_queries):
                category_spatial_masks[
                    superclass_id, :image_gt_masks.shape[1], :image_gt_masks.shape[2]
                ] = image_gt_masks[image_superclass_ids == superclass_id].bool().any(dim=0)
            
            new_targets.append({
                "masks": class_masks,
                "category_spatial_masks": category_spatial_masks,
                "text_category_labels": text_category_labels,
                "empty": torch.tensor(
                    data_per_image['empty'] or augmented_no_target[index],
                    dtype=torch.bool, device=self.device,
                ),
            })
        return new_targets

    def refer_inference(self, query_masks, category_existence_logits, no_target_logit):
        category_present = category_existence_logits >= self.cate_exist_logit_threshold
        mask_pred = (
            (query_masks.sigmoid() > self.object_mask_threshold)
            & category_present[:, None, None]
        ).any(dim=0, keepdim=True).to(query_masks.dtype)
        no_target_score = no_target_logit - self.no_target_logit_threshold
        mask_pred = mask_pred * (no_target_score <= 0).to(mask_pred.dtype)
        nt_pred = torch.stack([torch.zeros_like(no_target_score), no_target_score])
        return mask_pred, nt_pred
