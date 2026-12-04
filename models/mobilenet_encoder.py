"""
MobileNetV3 Encoder
-------------------
Extracts multi-scale local features.
"""

import torch
import torch.nn as nn
from torchvision.models import (
    mobilenet_v3_large,
    MobileNet_V3_Large_Weights,
)


class MobileNetV3Encoder(nn.Module):

    def __init__(self, pretrained=True):

        super().__init__()

        if pretrained:
            backbone = mobilenet_v3_large(
                weights=MobileNet_V3_Large_Weights.DEFAULT
            )
        else:
            backbone = mobilenet_v3_large(weights=None)

        self.features = backbone.features

    def forward(self, x):

        features = {}

        for idx, layer in enumerate(self.features):

            x = layer(x)

            # MobileNetV3 feature maps
            if idx == 1:
                features["f1"] = x      # 16 ×112×112

            elif idx == 3:
                features["f2"] = x      # 24 ×56×56

            elif idx == 6:
                features["f3"] = x      # 40 ×28×28

            elif idx == 16:
                features["f4"] = x      # 960 ×7×7

        return features


if __name__ == "__main__":

    model = MobileNetV3Encoder()

    x = torch.randn(1, 3, 224, 224)

    outputs = model(x)

    for k, v in outputs.items():

        print(k, v.shape)