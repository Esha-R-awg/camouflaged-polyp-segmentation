"""
Hybrid CNN-Transformer Network
--------------------------------
MobileNetV3 + Swin Tiny + Multi-scale Fusion + U-Net Decoder
"""

import torch
import torch.nn as nn

from models.mobilenet_encoder import MobileNetV3Encoder
from models.swin_encoder import SwinEncoder
from models.fusion import MultiScaleFusion
from models.decoder import UNetDecoder


class HybridModel(nn.Module):

    def __init__(self):

        super().__init__()

        # CNN Branch
        self.mobile_encoder = MobileNetV3Encoder(
            pretrained=True
        )

        # Transformer Branch
        self.swin_encoder = SwinEncoder(
            pretrained=True
        )

        # Fusion
        self.fusion = MultiScaleFusion()

        # Decoder
        self.decoder = UNetDecoder()

    def forward(self, x):

        # CNN Features
        mobile_features = self.mobile_encoder(x)

        # Swin Features
        swin_features = self.swin_encoder(x)

        # Feature Fusion
        fused_features = self.fusion(
            mobile_features,
            swin_features
        )

        # Decoder
        output = self.decoder(
            fused_features
        )

        return output


# =====================================================
# Test
# =====================================================

if __name__ == "__main__":

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    model = HybridModel().to(device)

    x = torch.randn(
        1,
        3,
        224,
        224
    ).to(device)

    y = model(x)

    print("=" * 50)
    print("Input :", x.shape)
    print("Output:", y.shape)
    print("=" * 50)