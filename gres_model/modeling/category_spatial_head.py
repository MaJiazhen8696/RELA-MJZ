import torch.nn.functional as F
from torch import nn


class CategorySpatialHead(nn.Module):
    def __init__(self, input_shape, hidden_dim, num_categories):
        super().__init__()
        self.lateral_s8 = self.make_lateral(input_shape["res3"].channels, hidden_dim)
        self.lateral_s16 = self.make_lateral(input_shape["res4"].channels, hidden_dim)
        self.lateral_s32 = self.make_lateral(input_shape["res5"].channels, hidden_dim)
        self.output_s16 = self.make_output(hidden_dim)
        self.output_s8 = self.make_output(hidden_dim)
        self.predictor = nn.Conv2d(hidden_dim, num_categories, kernel_size=1)

    @staticmethod
    def make_lateral(in_channels, hidden_dim):
        return nn.Sequential(
            nn.Conv2d(in_channels, hidden_dim, kernel_size=1, bias=False),
            nn.GroupNorm(32, hidden_dim),
        )

    @staticmethod
    def make_output(hidden_dim):
        return nn.Sequential(
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(32, hidden_dim),
            nn.GELU(),
        )

    def forward(self, features):
        feature_s32 = self.lateral_s32(features["vis5"])
        feature_s16 = self.lateral_s16(features["vis4"]) + F.interpolate(
            feature_s32, size=features["vis4"].shape[-2:], mode="bilinear", align_corners=False,
        )
        feature_s16 = self.output_s16(feature_s16)
        feature_s8 = self.lateral_s8(features["vis3"]) + F.interpolate(
            feature_s16, size=features["vis3"].shape[-2:], mode="bilinear", align_corners=False,
        )
        return self.predictor(self.output_s8(feature_s8))
