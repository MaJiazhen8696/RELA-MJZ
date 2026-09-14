from typing import Tuple

import torch
from torch import nn
from torch.nn import functional as F

from transformers import BertModel

from detectron2.config import configurable
from detectron2.data import MetadataCatalog
from detectron2.modeling import META_ARCH_REGISTRY, build_backbone, build_sem_seg_head
from detectron2.modeling.backbone import Backbone
from detectron2.modeling.postprocessing import sem_seg_postprocess
from detectron2.structures import ImageList, Instances, BitMasks
from detectron2.utils.memory import retry_if_cuda_oom

from .modeling.criterion import ReferringCriterion
from .modeling.matcher import HungarianMatcher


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
    ):

        super().__init__()
        self.backbone = backbone
        self.sem_seg_head = sem_seg_head
        self.criterion = criterion
        self.num_queries = num_queries
        self.overlap_threshold = overlap_threshold
        self.object_mask_threshold = object_mask_threshold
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

    @classmethod
    def from_config(cls, cfg):
        backbone = build_backbone(cfg)
        sem_seg_head = build_sem_seg_head(cfg, backbone.output_shape())

        text_encoder = BertModel.from_pretrained(cfg.REFERRING.BERT_TYPE)
        for parameter in text_encoder.pooler.parameters():
            parameter.requires_grad = False

        weight_dict = {"loss_inst_dice": 4.0,
                       "loss_inst_bce": 2.0,
                       "loss_aux_dice": 1.0,
                       "loss_aux_bce": 0.5,
                       "loss_region_relevance": 2.0,
                       "loss_annotated_region_relevance": 1.0,
                       "loss_assign": 0.5,
                       }

        matcher = HungarianMatcher(cost_bce=5.0, cost_dice=5.0)

        criterion = ReferringCriterion(
            weight_dict=weight_dict,
            matcher=matcher,
        )

        return {
            "backbone": backbone,
            "sem_seg_head": sem_seg_head,
            "criterion": criterion,
            "num_queries": cfg.MODEL.MASK_FORMER.NUM_OBJECT_QUERIES,
            "object_mask_threshold": cfg.MODEL.MASK_FORMER.TEST.OBJECT_MASK_THRESHOLD,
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

        lang_output = self.text_encoder(lang_emb, attention_mask=lang_mask)
        lang_feat = lang_output.last_hidden_state
        lang_pooler_output = lang_output.pooler_output

        lang_feat = lang_feat.permute(0, 2, 1)  # (B, 768, N_l) to make Conv1d happy
        lang_mask = lang_mask.unsqueeze(dim=-1)  # (batch, N_l, 1)

        targets = self.prepare_targets(batched_inputs, images) if self.training else None
        features = self.backbone(images.tensor, lang_feat, lang_mask)
        outputs = self.sem_seg_head(
            features,
            lang_feat,
            lang_mask,
            lang_pooler_output,
            targets,
        )

        if self.training:
            losses = self.criterion(outputs, targets)

            for k in list(losses.keys()):
                if k in self.criterion.weight_dict:
                    losses[k] *= self.criterion.weight_dict[k]
                else:
                    losses.pop(k)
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

            relevance_pred_results = outputs["region_relevance_logits"]
            pooled_mask_valid_results = outputs["pooled_mask_valid"]

            del outputs

            processed_results = []
            for mask_pred_result, relevance_pred_result, pooled_mask_valid_result, input_per_image, image_size in zip(
                mask_pred_results,
                relevance_pred_results,
                pooled_mask_valid_results,
                batched_inputs,
                images.image_sizes,
            ):
                processed_results.append({})
                r, nt = retry_if_cuda_oom(self.refer_inference)(
                    mask_pred_result,
                    relevance_pred_result,
                    pooled_mask_valid_result,
                )
                processed_results[-1]["ref_seg"] = r
                processed_results[-1]["nt_label"] = nt

            return processed_results

    def prepare_targets(self, batched_inputs, images):
        h_pad, w_pad = images.tensor.shape[-2:]
        new_targets = []

        for data_per_image in batched_inputs:
            # pad instances
            targets_per_image = data_per_image['instances'].to(self.device)
            gt_masks = targets_per_image.gt_masks
            padded_masks = torch.zeros((gt_masks.shape[0], h_pad, w_pad), dtype=gt_masks.dtype, device=gt_masks.device)
            padded_masks[:, : gt_masks.shape[1], : gt_masks.shape[2]] = gt_masks
            candidate_masks = data_per_image["candidate_masks"].to(self.device)
            padded_candidate_masks = torch.zeros(
                (candidate_masks.shape[0], h_pad, w_pad),
                dtype=candidate_masks.dtype,
                device=candidate_masks.device,
            )
            padded_candidate_masks[:, : candidate_masks.shape[1], : candidate_masks.shape[2]] = candidate_masks

            is_empty = torch.tensor(data_per_image['empty'], dtype=targets_per_image.gt_classes.dtype
, device=targets_per_image.gt_classes.device)
            target_dict = {
                    "labels": targets_per_image.gt_classes,
                    "masks": padded_masks,
                    "empty": is_empty,
                    "candidate_masks": padded_candidate_masks,
                }

            new_targets.append(target_dict)
        return new_targets

    def refer_inference(self, query_masks, region_relevance_logits, pooled_mask_valid):
        query_masks = query_masks[1:]
        relevance = region_relevance_logits.sigmoid()
        relevance = relevance * pooled_mask_valid.to(relevance.dtype)
        tau = 0.5
        relevance_max = relevance.max()
        selected = (relevance > tau) & pooled_mask_valid

        if selected.any():
            mask_pred = query_masks[selected].sigmoid().max(dim=0, keepdim=True).values
        else:
            mask_pred = query_masks.new_zeros((1, query_masks.shape[-2], query_masks.shape[-1]))

        nt_pred = torch.stack([relevance_max - tau, tau - relevance_max])
        return mask_pred, nt_pred
