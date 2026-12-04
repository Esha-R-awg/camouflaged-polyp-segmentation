"""
U-Net Decoder
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ==========================================================
# Double Convolution Block
# ==========================================================

class DoubleConv(nn.Module):

    def __init__(self, in_channels, out_channels):

        super().__init__()

        self.block = nn.Sequential(

            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=3,
                padding=1,
                bias=False
            ),

            nn.BatchNorm2d(out_channels),

            nn.ReLU(inplace=True),

            nn.Conv2d(
                out_channels,
                out_channels,
                kernel_size=3,
                padding=1,
                bias=False
            ),

            nn.BatchNorm2d(out_channels),

            nn.ReLU(inplace=True)

        )

    def forward(self, x):

        return self.block(x)


# ==========================================================
# Decoder Block
# ==========================================================

class DecoderBlock(nn.Module):

    def __init__(
        self,
        in_channels,
        skip_channels,
        out_channels
    ):

        super().__init__()

        self.up = nn.ConvTranspose2d(

            in_channels,

            out_channels,

            kernel_size=2,

            stride=2

        )

        self.conv = DoubleConv(

            out_channels + skip_channels,

            out_channels

        )

    def forward(self, x, skip):

        x = self.up(x)

        if x.shape[-2:] != skip.shape[-2:]:

            x = F.interpolate(

                x,

                size=skip.shape[-2:],

                mode="bilinear",

                align_corners=False

            )

        x = torch.cat(

            [x, skip],

            dim=1

        )

        x = self.conv(x)

        return x


# ==========================================================
# Decoder
# ==========================================================

class UNetDecoder(nn.Module):

    def __init__(self):

        super().__init__()

        self.decoder4 = DecoderBlock(
            768,
            384,
            384
        )

        self.decoder3 = DecoderBlock(
            384,
            192,
            192
        )

        self.decoder2 = DecoderBlock(
            192,
            96,
            96
        )

        self.decoder1 = DecoderBlock(
            96,
            16,
            64
        )

        self.final_conv = nn.Sequential(

            nn.Conv2d(

                64,

                32,

                kernel_size=3,

                padding=1

            ),

            nn.ReLU(inplace=True),

            nn.Conv2d(

                32,

                1,

                kernel_size=1

            )

        )

    def forward(
        self,
        features
    ):

        f1 = features["f1"]

        f2 = features["f2"]

        f3 = features["f3"]

        s3 = features["s3"]

        f4 = features["f4"]

        x = self.decoder4(
            f4,
            s3
        )

        x = self.decoder3(
            x,
            f3
        )

        x = self.decoder2(
            x,
            f2
        )

        x = self.decoder1(
            x,
            f1
        )
                # Final Upsampling
        x = F.interpolate(
            x,
            scale_factor=2,
            mode="bilinear",
            align_corners=False
        )

        x = self.final_conv(x)

        return x


# ==========================================================
# Test
# ==========================================================

if __name__ == "__main__":

    features = {

        "f1": torch.randn(1, 16, 112, 112),

        "f2": torch.randn(1, 96, 56, 56),

        "f3": torch.randn(1, 192, 28, 28),

        "s3": torch.randn(1, 384, 14, 14),

        "f4": torch.randn(1, 768, 7, 7)

    }

    model = UNetDecoder()

    output = model(features)

    print(output.shape)