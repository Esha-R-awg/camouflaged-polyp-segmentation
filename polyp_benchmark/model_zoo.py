"""
Model registry. The original repo files under models/ are used unchanged.

  hybrid     : the existing MobileNetV3-L + Swin-T + concat fusion + U-Net decoder (baseline)
  camo_base  : new slim decoder, plain fusion, no attention
  camo_se    : + standard SE channel attention (control)
  camo_mcca  : + Mucosa-Contrast Channel Attention
  camo_hgf   : + highlight-gated fusion
  camo_full  : highlight-gated fusion + MCCA
  camo_base448 / camo_sa448 / camo_csc448 : phase 2, 448 x 448 input
      (no extra module / spatial-attention control / Center-Surround Contrast)
"""

import sys
from pathlib import Path

import torch.nn as nn

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
for p in (str(REPO_ROOT), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

from camo_model import VARIANTS, CamoPolypNet, deep_supervision_loss  # noqa: E402

MODEL_INPUT_SIZE = {"hybrid": 224, **{k: v.get("img_size", 224) for k, v in VARIANTS.items()}}


def build_model(name, pretrained=True):
    if name == "hybrid":
        import models.hybrid_model as hm
        if pretrained:
            return hm.HybridModel()
        # Same architecture without downloading ImageNet weights (smoke tests)
        m = hm.HybridModel.__new__(hm.HybridModel)
        nn.Module.__init__(m)
        m.mobile_encoder = hm.MobileNetV3Encoder(pretrained=False)
        m.swin_encoder = hm.SwinEncoder(pretrained=False)
        m.fusion = hm.MultiScaleFusion()
        m.decoder = hm.UNetDecoder()
        return m
    if name in VARIANTS:
        return CamoPolypNet(**VARIANTS[name], pretrained=pretrained)
    raise ValueError(f"Unknown model '{name}'. Available: {list(MODEL_INPUT_SIZE)}")


def build_loss(name):
    """hybrid keeps its original Dice + BCE loss; new models use deep-supervised structure loss."""
    if name == "hybrid":
        from losses.losses import DiceBCELoss
        return DiceBCELoss()
    return deep_supervision_loss
