import math
from typing import Tuple

import torch
from torch import nn
from torch.nn import functional as F

from transformers import BertModel

from detectron2.config import configurable
from detectron2.data import MetadataCatalog
from detectron2.modeling import META_ARCH_REGISTRY, build_backbone, build_sem_seg_head
from detectron2.modeling.backbone import Backbone
from detectron2.structures import ImageList
from detectron2.utils.events import get_event_storage
from detectron2.utils.memory import retry_if_cuda_oom

from .modeling.criterion import ReferringCriterion
from .modeling.categories import COCO_TO_SUPERCLASS
from .modeling.visual_fpn import VisualFPN
from .modeling.visual_prior_head import VisualPriorHead


@META_ARCH_REGISTRY.register()
class GRES(nn.Module):
    @configurable
    def __init__(
        self,
        *,
        backbone: Backbone,
        sem_seg_head: nn.Module,
        criterion: nn.Module,
        num_queries: int,
        object_mask_threshold: float,
        no_target_threshold: float,
        overlap_threshold: float,
        metadata,
        size_divisibility: int,
        sem_seg_postprocess_before_inference: bool,
        pixel_mean: Tuple[float],
        pixel_std: Tuple[float],
        # inference
        semantic_on: bool,
        panoptic_on: bool,
        instance_on: bool,
        test_topk_per_image: int,
        lang_backbone: nn.Module,
        single_target_text_swap_prob: float,
        gt_category_decay_iters: float,
    ):

        super().__init__()
        self.backbone = backbone
        self.visual_fpn = VisualFPN(backbone.output_shape(), conv_dim=256)
        self.visual_prior_head = VisualPriorHead(self.visual_fpn.out_channels)
        self.sem_seg_head = sem_seg_head
        self.criterion = criterion
        self.num_queries = num_queries
        self.overlap_threshold = overlap_threshold
        self.object_mask_threshold = object_mask_threshold
        self.no_target_logit_threshold = math.log(no_target_threshold / (1.0 - no_target_threshold))
        category_to_superclass = torch.full((max(COCO_TO_SUPERCLASS) + 1,), -1, dtype=torch.long)
        for category_id, superclass_id in COCO_TO_SUPERCLASS.items():
            category_to_superclass[category_id] = superclass_id
        self.register_buffer("category_to_superclass", category_to_superclass, False)
        self.metadata = metadata
        if size_divisibility < 0:
            # use backbone size_divisibility if not set
            size_divisibility = self.backbone.size_divisibility
        self.size_divisibility = size_divisibility
        self.sem_seg_postprocess_before_inference = sem_seg_postprocess_before_inference
        self.register_buffer("pixel_mean", torch.Tensor(pixel_mean).view(-1, 1, 1), False)
        self.register_buffer("pixel_std", torch.Tensor(pixel_std).view(-1, 1, 1), False)

        # additional args
        self.semantic_on = semantic_on
        self.instance_on = instance_on
        self.panoptic_on = panoptic_on
        self.test_topk_per_image = test_topk_per_image

        if not self.semantic_on:
            assert self.sem_seg_postprocess_before_inference

        # language backbone
        self.text_encoder = lang_backbone
        self.text_category_head = nn.Sequential(
            nn.Linear(lang_backbone.config.hidden_size, 128),
            nn.GELU(),
            nn.Linear(128, num_queries),
        )
        self.single_target_text_swap_prob = single_target_text_swap_prob
        self.gt_category_decay_iters = gt_category_decay_iters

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
            "loss_no_target": cfg.MODEL.MASK_FORMER.NO_TARGET_WEIGHT,
            "loss_text_category": cfg.MODEL.MASK_FORMER.TEXT_CATEGORY_WEIGHT,
            "loss_visual_prior": cfg.MODEL.MASK_FORMER.VISUAL_PRIOR_WEIGHT,
        }

        criterion = ReferringCriterion(
            weight_dict=weight_dict,
            empty_class_weight=cfg.MODEL.MASK_FORMER.EMPTY_CLASS_WEIGHT,
        )

        return {
            "backbone": backbone,
            "sem_seg_head": sem_seg_head,
            "criterion": criterion,
            "num_queries": cfg.MODEL.MASK_FORMER.NUM_OBJECT_QUERIES,
            "object_mask_threshold": cfg.MODEL.MASK_FORMER.TEST.OBJECT_MASK_THRESHOLD,
            "no_target_threshold": cfg.MODEL.MASK_FORMER.TEST.NO_TARGET_THRESHOLD,
            "overlap_threshold": cfg.MODEL.MASK_FORMER.TEST.OVERLAP_THRESHOLD,
            "metadata": MetadataCatalog.get(cfg.DATASETS.TRAIN[0]),
            "size_divisibility": cfg.MODEL.MASK_FORMER.SIZE_DIVISIBILITY,
            "sem_seg_postprocess_before_inference": (
                cfg.MODEL.MASK_FORMER.TEST.SEM_SEG_POSTPROCESSING_BEFORE_INFERENCE
                or cfg.MODEL.MASK_FORMER.TEST.PANOPTIC_ON
                or cfg.MODEL.MASK_FORMER.TEST.INSTANCE_ON
            ),
            "pixel_mean": cfg.MODEL.PIXEL_MEAN,
            "pixel_std": cfg.MODEL.PIXEL_STD,
            # inference
            "semantic_on": cfg.MODEL.MASK_FORMER.TEST.SEMANTIC_ON,
            "instance_on": cfg.MODEL.MASK_FORMER.TEST.INSTANCE_ON,
            "panoptic_on": cfg.MODEL.MASK_FORMER.TEST.PANOPTIC_ON,
            "test_topk_per_image": cfg.TEST.DETECTIONS_PER_IMAGE,
            "lang_backbone": text_encoder,
            "single_target_text_swap_prob": cfg.REFERRING.SINGLE_TARGET_TEXT_SWAP_PROB,
            "gt_category_decay_iters": 0.3 * cfg.SOLVER.MAX_ITER,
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
        text_category_logits = self.text_category_head(lang_feat[:, 0, :])
        category_weights = F.logsigmoid(text_category_logits.float()).softmax(dim=-1)

        if self.training:
            targets = self.prepare_targets(batched_inputs, images, augmented_no_target)
            gt_ratio = 0.2 * max(1.0 - get_event_storage().iter / self.gt_category_decay_iters, 0.0)
            if gt_ratio > 0:
                positive = ~torch.stack([target["empty"] for target in targets])
                gt_weights = torch.stack([target["text_category_labels"] for target in targets])[positive]
                gt_weights = gt_weights / gt_weights.sum(dim=-1, keepdim=True)
                mixed_weights = category_weights.clone()
                mixed_weights[positive] = (1.0 - gt_ratio) * category_weights[positive] + gt_ratio * gt_weights
                category_weights = mixed_weights

        lang_feat = lang_feat.permute(0, 2, 1)  # (B, 768, N_l) to make Conv1d happy
        lang_mask = lang_mask.unsqueeze(dim=-1)  # (batch, N_l, 1)

        features = self.backbone(images.tensor, lang_feat, lang_mask)
        visual_features = self.visual_fpn(features)
        visual_prior_logits = self.visual_prior_head(visual_features)
        outputs = self.sem_seg_head(features, lang_feat, lang_mask, category_weights)
        outputs["text_category_logits"] = text_category_logits
        outputs["visual_prior_logits"] = visual_prior_logits

        if self.training:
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

            no_target_pred_results = outputs["no_target_logits"]
            text_category_probs = outputs["text_category_logits"].float().sigmoid()
            visual_prior_probs = outputs["visual_prior_logits"].float().sigmoid()

            del outputs

            processed_results = []
            for mask_pred_result, no_target_pred_result, category_probs, prior_probs, image_size in zip(
                mask_pred_results,
                no_target_pred_results,
                text_category_probs,
                visual_prior_probs,
                images.image_sizes,
            ):
                processed_results.append({})
                r, nt = retry_if_cuda_oom(self.refer_inference)(
                    mask_pred_result[:, :image_size[0], :image_size[1]],
                    no_target_pred_result,
                )
                processed_results[-1]["ref_seg"] = r
                processed_results[-1]["nt_label"] = nt
                processed_results[-1]["text_category_probs"] = category_probs
                processed_results[-1]["visual_prior_probs"] = prior_probs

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
            gt_masks = targets_per_image.gt_masks
            category_ids = targets_per_image.gt_classes
            if augmented_no_target[index]:
                gt_masks = gt_masks[:0]
                category_ids = category_ids[:0]
            superclass_ids = self.category_to_superclass[category_ids]
            text_category_labels = torch.zeros(self.num_queries, device=self.device)
            text_category_labels[superclass_ids] = 1.0
            class_masks = torch.zeros(
                (self.num_queries, h_pad, w_pad), dtype=torch.bool, device=self.device,
            )
            for superclass_id in range(self.num_queries):
                class_masks[superclass_id, :gt_masks.shape[1], :gt_masks.shape[2]] = (
                    gt_masks[superclass_ids == superclass_id].bool().any(dim=0)
                )
            new_targets.append({
                "masks": class_masks,
                "visual_prior_targets": data_per_image["visual_prior_targets"].to(self.device),
                "text_category_labels": text_category_labels,
                "empty": torch.tensor(
                    data_per_image['empty'] or augmented_no_target[index],
                    dtype=torch.bool, device=self.device,
                ),
            })
        return new_targets

    def refer_inference(self, query_masks, no_target_logit):
        mask_pred = (query_masks.sigmoid() > self.object_mask_threshold).any(dim=0, keepdim=True)
        no_target_score = no_target_logit - self.no_target_logit_threshold
        mask_pred = (mask_pred & (no_target_score <= 0)).to(query_masks.dtype)
        nt_pred = torch.stack([torch.zeros_like(no_target_score), no_target_score])
        return mask_pred, nt_pred
