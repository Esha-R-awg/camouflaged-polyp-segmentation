"""
Swin Tiny Encoder
-----------------
Extracts multi-scale global features using Swin Transformer.
"""

import torch
import torch.nn as nn
import timm


class SwinEncoder(nn.Module):

    def __init__(self, pretrained=True):

        super().__init__()

        self.backbone = timm.create_model(
            "swin_tiny_patch4_window7_224",
            pretrained=pretrained,
            features_only=True,
            out_indices=(0, 1, 2, 3)
        )

        # Actual Swin Tiny channels
        self.channels = [96, 192, 384, 768]

    def forward(self, x):

        features = self.backbone(x)

        outputs = {}

        for i, feat in enumerate(features):

            # NHWC -> NCHW
            feat = feat.permute(0, 3, 1, 2).contiguous()

            outputs[f"s{i+1}"] = feat

        return outputs


if __name__ == "__main__":

    model = SwinEncoder()

    x = torch.randn(1, 3, 224, 224)

    outputs = model(x)

    for k, v in outputs.items():

        print(k, v.shape)