"""
Loss Functions
--------------
Dice Loss
BCE Loss
Combined Dice + BCE Loss
"""

import torch
import torch.nn as nn


# ==========================================================
# Dice Loss
# ==========================================================

class DiceLoss(nn.Module):

    def __init__(self, smooth=1.0):

        super().__init__()

        self.smooth = smooth

    def forward(self, prediction, target):

        prediction = torch.sigmoid(prediction)

        prediction = prediction.view(-1)

        target = target.view(-1)

        intersection = (prediction * target).sum()

        dice = (

            2.0 * intersection + self.smooth

        ) / (

            prediction.sum()

            + target.sum()

            + self.smooth

        )

        return 1 - dice


# ==========================================================
# BCE + Dice
# ==========================================================

class DiceBCELoss(nn.Module):

    def __init__(self):

        super().__init__()

        self.bce = nn.BCEWithLogitsLoss()

        self.dice = DiceLoss()

    def forward(self, prediction, target):

        bce_loss = self.bce(

            prediction,

            target

        )

        dice_loss = self.dice(

            prediction,

            target

        )

        return bce_loss + dice_loss


# ==========================================================
# Test
# ==========================================================

if __name__ == "__main__":

    prediction = torch.randn(

        2,

        1,

        224,

        224

    )

    target = torch.randint(

        0,

        2,

        (

            2,

            1,

            224,

            224

        )

    ).float()

    criterion = DiceBCELoss()

    loss = criterion(

        prediction,

        target

    )

    print("Loss :", loss.item())