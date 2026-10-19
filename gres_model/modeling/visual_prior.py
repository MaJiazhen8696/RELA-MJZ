import fvcore.nn.weight_init as weight_init
from torch import nn
from torch.nn import functional as F

from .categories import SUPERCLASS_NAMES


class VisualFPN(nn.Module):
    """Fuse pre-PWAM vis3/vis4/vis5 into a stride-8 feature map."""

    def __init__(self, input_shape, conv_dim=256):
        super().__init__()
        self.in_features = ("vis5", "vis4", "vis3")
        self.out_channels = conv_dim
        self.stride = input_shape["vis3"].stride

        self.lateral_convs = nn.ModuleDict()
        for name in self.in_features:
            projection = nn.Conv2d(input_shape[name].channels, conv_dim, kernel_size=1, bias=False)
            weight_init.c2_xavier_fill(projection)
            self.lateral_convs[name] = nn.Sequential(
                projection,
                nn.GroupNorm(32, conv_dim),
            )

        self.output_convs = nn.ModuleDict()
        for name in self.in_features[1:]:
            convolution = nn.Conv2d(conv_dim, conv_dim, kernel_size=3, padding=1, bias=False)
            weight_init.c2_xavier_fill(convolution)
            self.output_convs[name] = nn.Sequential(
                convolution,
                nn.GroupNorm(32, conv_dim),
                nn.ReLU(),
            )

    def forward(self, features):
        """Return [B, conv_dim, H_vis3, W_vis3] from the backbone feature dict."""
        x = self.lateral_convs["vis5"](features["vis5"])
        for name in self.in_features[1:]:
            lateral = self.lateral_convs[name](features[name])
            x = F.interpolate(x, size=lateral.shape[-2:], mode="bilinear", align_corners=False)
            x = self.output_convs[name](lateral + x)
        return x


class VisualPriorHead(nn.Module):
    """Predict superclass prior logits from the stride-8 VisualFPN features."""

    def __init__(self, in_channels=256):
        super().__init__()
        self.class_projection = nn.Conv2d(
            in_channels, len(SUPERCLASS_NAMES), kernel_size=1, bias=False,
        )
        weight_init.c2_xavier_fill(self.class_projection)

    def forward(self, visual_features):
        """Return [B, 12, H/8, W/8] logits in SUPERCLASS_NAMES order."""
        return self.class_projection(visual_features)
