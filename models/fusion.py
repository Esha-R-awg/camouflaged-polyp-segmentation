"""
Multi-scale Fusion Module
-------------------------
Projects MobileNet features to Swin dimensions and fuses them.
Keeps the highest-resolution MobileNet feature (f1) for decoder skip connection.
"""

import torch
import torch.nn as nn


# =====================================================
# Projection Layer
# =====================================================

class ConvProjection(nn.Module):

    def __init__(self, in_channels, out_channels):

        super().__init__()

        self.block = nn.Sequential(

            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=1,
                bias=False
            ),

            nn.BatchNorm2d(out_channels),

            nn.ReLU(inplace=True)

        )

    def forward(self, x):

        return self.block(x)


# =====================================================
# Fusion Block
# =====================================================

class FusionBlock(nn.Module):

    def __init__(self, channels):

        super().__init__()

        self.block = nn.Sequential(

            nn.Conv2d(
                channels * 2,
                channels,
                kernel_size=3,
                padding=1,
                bias=False
            ),

            nn.BatchNorm2d(channels),

            nn.ReLU(inplace=True),

            nn.Conv2d(
                channels,
                channels,
                kernel_size=3,
                padding=1,
                bias=False
            ),

            nn.BatchNorm2d(channels),

            nn.ReLU(inplace=True)

        )

    def forward(self, cnn, swin):

        x = torch.cat(
            [cnn, swin],
            dim=1
        )

        return self.block(x)


# =====================================================
# Multi-scale Fusion
# =====================================================

class MultiScaleFusion(nn.Module):

    def __init__(self):

        super().__init__()

        # MobileNet → Swin

        self.proj2 = ConvProjection(24, 96)

        self.proj3 = ConvProjection(40, 192)

        self.proj4 = ConvProjection(960, 768)

        self.proj_s3 = nn.Sequential(
            nn.Conv2d(384, 384, kernel_size=1, bias=False),
            nn.BatchNorm2d(384),
            nn.ReLU(inplace=True)
        )

        # Fusion

        self.fuse2 = FusionBlock(96)

        self.fuse3 = FusionBlock(192)

        self.fuse4 = FusionBlock(768)

    def forward(self, mobile, swin):

        f1 = mobile["f1"]

        f2 = self.proj2(mobile["f2"])
        f3 = self.proj3(mobile["f3"])
        f4 = self.proj4(mobile["f4"])

        f2 = self.fuse2(f2, swin["s1"])
        f3 = self.fuse3(f3, swin["s2"])
        f4 = self.fuse4(f4, swin["s4"])

        s3 = self.proj_s3(swin["s3"])

        return {

            "f1": f1,

            "f2": f2,

            "f3": f3,

            "s3": s3,

            "f4": f4

        }


# =====================================================
# Test
# =====================================================

if __name__ == "__main__":

    mobile = {

        "f1": torch.randn(1,16,112,112),

        "f2": torch.randn(1,24,56,56),

        "f3": torch.randn(1,40,28,28),

        "f4": torch.randn(1,960,7,7)

    }

    swin = {

        "s1": torch.randn(1,96,56,56),

        "s2": torch.randn(1,192,28,28),

        "s4": torch.randn(1,768,7,7)

    }

    model = MultiScaleFusion()

    outputs = model(
        mobile,
        swin
    )

    for k,v in outputs.items():

        print(k,v.shape)