from torch import nn

from .backbone import ResNet50
from .decoder import CascadedRegionDecoder
from .encoder import HybridEncoder

IMAGE_SIZE = 640


class TPGCAT(nn.Module):
    def __init__(self):
        super().__init__()
        size = (IMAGE_SIZE, IMAGE_SIZE)
        self.backbone = ResNet50()
        self.decoder = CascadedRegionDecoder(eval_spatial_size=size)
        self.encoder = HybridEncoder(eval_spatial_size=size)

    def forward(self, images, targets=None):
        return self.decoder(self.encoder(self.backbone(images)), targets)
