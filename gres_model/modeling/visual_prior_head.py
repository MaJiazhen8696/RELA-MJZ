import fvcore.nn.weight_init as weight_init
from torch import nn

from .categories import SUPERCLASS_NAMES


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
