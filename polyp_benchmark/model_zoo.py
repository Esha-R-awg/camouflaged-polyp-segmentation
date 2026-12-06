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

# Final-phase recipes: same architectures, different training choices.
#   name                  architecture  loss                         augmentation
RECIPES = {
    "hybrid_struct":     ("hybrid",    "structure (final output)",   "default"),
    "camo_base_nods":    ("camo_base", "structure (final output)",   "default"),
    "camo_base_dicebce": ("camo_base", "Dice+BCE, deep supervision", "default"),
    "camo_base_aug":     ("camo_base", "structure, deep supervision", "cross-hospital"),
}

MODEL_INPUT_SIZE = {"hybrid": 224, **{k: v.get("img_size", 224) for k, v in VARIANTS.items()},
                    **{k: 224 for k in RECIPES}}


def architecture(name):
    return RECIPES[name][0] if name in RECIPES else name


def augmentation(name):
    return "strong" if name in RECIPES and RECIPES[name][2] == "cross-hospital" else "default"


def build_model(name, pretrained=True):
    name = architecture(name)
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
    """hybrid keeps its original Dice + BCE loss; new models use deep-supervised structure loss.
    Final-phase recipes swap one choice at a time (see RECIPES)."""
    from camo_model import structure_loss
    from losses.losses import DiceBCELoss
    if name == "hybrid":
        return DiceBCELoss()
    if name in ("hybrid_struct", "camo_base_nods"):
        # structure loss on the final (finest) output only
        return lambda out, m: structure_loss(out[0] if isinstance(out, list) else out, m)
    if name == "camo_base_dicebce":
        dbce = DiceBCELoss()
        return lambda out, m: sum(dbce(o, m) for o in (out if isinstance(out, list) else [out]))
    return deep_supervision_loss
