"""
Camouflage-aware polyp segmentation network (proposed model) and its ablation variants.

Backbone (unchanged from the repo): MobileNetV3-Large + Swin-T, used in parallel.
Proposed parts:
  * Highlight-gated fusion (HGF): a parameter-free specular-highlight map, computed
    from the input image, down-weights CNN features where highlights are, so the
    Swin branch supplies context there. One learnable strength per scale.
  * Mucosa-Contrast Channel Attention (MCCA): at each decoder stage, the previous
    stage's coarse polyp map gives a soft "inside" region and a soft ring of
    surrounding mucosa; each channel is weighted by how differently it responds
    inside vs. in the ring.
  * Deep supervision: a prediction at every decoder stage (1/32, 1/16, 1/8, 1/4).

  * Center-Surround Contrast (CSC, phase 2): prior-free local contrast on the fused
    skip features. Each location is compared with its local surroundings at two
    scales (the local-contrast idea used for infrared small-target detection), giving
    a spatial map that lights up small blobs which differ from nearby mucosa even
    when the coarse prediction has missed them.

Variants (all share everything else, so ablations are fair):
  phase 1 (224 x 224 input)
  camo_base : plain fusion, no attention
  camo_se   : plain fusion, standard SE channel attention (control for MCCA)
  camo_mcca : plain fusion, MCCA
  camo_hgf  : HGF, no attention
  camo_full : HGF + MCCA
  phase 2 (448 x 448 input, targets small / missed polyps)
  camo_base448 : plain fusion, no attention
  camo_sa448   : + plain spatial attention (control: same shape, no contrast)
  camo_csc448  : + Center-Surround Contrast (proposed)
"""

import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from models.mobilenet_encoder import MobileNetV3Encoder  # noqa: E402  (repo file, unchanged)
from models.swin_encoder import SwinEncoder              # noqa: E402  (repo file, unchanged)

VARIANTS = {
    "camo_base": dict(fusion="plain", attn="none"),
    "camo_se":   dict(fusion="plain", attn="se"),
    "camo_mcca": dict(fusion="plain", attn="mcca"),
    "camo_hgf":  dict(fusion="hgf",   attn="none"),
    "camo_full": dict(fusion="hgf",   attn="mcca"),
    "camo_base448": dict(fusion="plain", attn="none", img_size=448),
    "camo_sa448":   dict(fusion="plain", attn="none", skip="sa",  img_size=448),
    "camo_csc448":  dict(fusion="plain", attn="none", skip="csc", img_size=448),
}

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
HL_V, HL_S = 230 / 255.0, 40 / 255.0      # same rule as attributes.py
MOBILE_TAPS = {3: 24, 6: 40, 12: 112, 16: 960}   # MobileNetV3-L stage outputs at 1/4, 1/8, 1/16, 1/32
SWIN_CH = (96, 192, 384, 768)


def conv_bn_relu(cin, cout, k=3):
    return nn.Sequential(nn.Conv2d(cin, cout, k, padding=k // 2, bias=False),
                         nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


def highlight_prior(x_norm):
    """Specular highlight map in [0,1] from an ImageNet-normalised batch (no parameters)."""
    mean = x_norm.new_tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    std = x_norm.new_tensor(IMAGENET_STD).view(1, 3, 1, 1)
    rgb = (x_norm * std + mean).clamp(0, 1)
    v = rgb.max(1, keepdim=True).values
    s = (v - rgb.min(1, keepdim=True).values) / (v + 1e-6)
    return ((v >= HL_V) & (s <= HL_S)).float()


class Fusion(nn.Module):
    """Project CNN and Swin features to C channels and fuse; optional highlight gating."""

    def __init__(self, c_cnn, c_swin, c, gated):
        super().__init__()
        self.p_cnn = conv_bn_relu(c_cnn, c, 1)
        self.p_swin = conv_bn_relu(c_swin, c, 1)
        self.fuse = conv_bn_relu(2 * c, c, 3)
        self.gated = gated
        if gated:
            self.strength = nn.Parameter(torch.tensor(2.0))   # sigmoid(2) = 0.88 at start

    def forward(self, cnn, swin, hl=None):
        a, b = self.p_cnn(cnn), self.p_swin(swin)
        if self.gated:
            h = F.adaptive_avg_pool2d(hl, a.shape[-2:])        # fraction of highlight pixels per cell
            a = a * (1 - torch.sigmoid(self.strength) * h)
        return self.fuse(torch.cat([a, b], 1))


class SE(nn.Module):
    """Standard squeeze-and-excitation (global pooling), the control for MCCA."""

    def __init__(self, c, r=4):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(c, c // r), nn.ReLU(inplace=True), nn.Linear(c // r, c))

    def forward(self, x, prior=None):
        w = torch.sigmoid(self.mlp(x.mean((2, 3))))[..., None, None]
        return x + x * w


class MCCA(nn.Module):
    """Mucosa-Contrast Channel Attention.

    prior: coarse polyp logits at this resolution (from the previous decoder stage).
    inside = sigmoid(prior); ring = soft dilation(inside) - inside, ring width `r` cells.
    Channel weight = MLP(|mean_inside - mean_ring|).
    """

    def __init__(self, c, ring, r=4):
        super().__init__()
        self.ring = ring
        self.mlp = nn.Sequential(nn.Linear(c, c // r), nn.ReLU(inplace=True), nn.Linear(c // r, c))

    def forward(self, x, prior):
        p = torch.sigmoid(prior)
        k = 2 * self.ring + 1
        ring = (F.max_pool2d(p, k, stride=1, padding=self.ring) - p).clamp(min=0)
        eps = 1e-6
        mu_in = (x * p).sum((2, 3)) / (p.sum((2, 3)) + eps)
        mu_ring = (x * ring).sum((2, 3)) / (ring.sum((2, 3)) + eps)
        w = torch.sigmoid(self.mlp((mu_in - mu_ring).abs()))[..., None, None]
        return x + x * w


class CenterSurroundContrast(nn.Module):
    """Prior-free local contrast on a skip feature map.

    d_k = center(3x3 mean) - surround(k x k mean), for k in `surrounds`.
    The contrasts give (a) a spatial attention map and (b) extra features added back.
    """

    def __init__(self, c, surrounds=(7, 15)):
        super().__init__()
        self.surrounds = surrounds
        n = c * len(surrounds)
        self.feat = nn.Sequential(nn.Conv2d(n, c, 1, bias=False), nn.BatchNorm2d(c))
        self.att = nn.Sequential(nn.Conv2d(n, c // 4, 1), nn.ReLU(inplace=True),
                                 nn.Conv2d(c // 4, 1, 3, padding=1))

    def contrasts(self, x):
        center = F.avg_pool2d(x, 3, stride=1, padding=1, count_include_pad=False)
        return torch.cat([center - F.avg_pool2d(x, k, stride=1, padding=k // 2,
                                                count_include_pad=False)
                          for k in self.surrounds], 1)

    def forward(self, x):
        d = self.contrasts(x)
        a = torch.sigmoid(self.att(d))
        self.last_map = a.detach()          # kept for visualisation
        return F.relu(x * (1 + a) + self.feat(d))


class SpatialAttentionControl(CenterSurroundContrast):
    """Same layers as CSC but fed the raw features instead of contrasts (control)."""

    def contrasts(self, x):
        return torch.cat([x] * len(self.surrounds), 1)


class CamoPolypNet(nn.Module):
    def __init__(self, fusion="hgf", attn="mcca", skip="none", img_size=224, c=64, pretrained=True):
        super().__init__()
        self.mobile = MobileNetV3Encoder(pretrained=pretrained).features
        if img_size == 224:
            self.swin = SwinEncoder(pretrained=pretrained)       # the repo's encoder, unchanged
        else:
            self.swin = SwinEncoder.__new__(SwinEncoder)          # same class, other input size
            nn.Module.__init__(self.swin)
            import timm
            self.swin.backbone = timm.create_model("swin_tiny_patch4_window7_224", pretrained=pretrained,
                                                   features_only=True, out_indices=(0, 1, 2, 3),
                                                   img_size=img_size)
            self.swin.channels = list(SWIN_CH)
        gated = fusion == "hgf"
        cnn_ch = list(MOBILE_TAPS.values())
        self.fusions = nn.ModuleList(Fusion(cnn_ch[i], SWIN_CH[i], c, gated) for i in range(4))
        # decoder: stages at 1/16, 1/8, 1/4 (ring widths ~16 px of the 224 input)
        self.dec = nn.ModuleList(conv_bn_relu(2 * c, c, 3) for _ in range(3))
        rings = (1, 2, 4)
        if attn == "mcca":
            self.attn = nn.ModuleList(MCCA(c, rings[i]) for i in range(3))
        elif attn == "se":
            self.attn = nn.ModuleList(SE(c) for _ in range(3))
        else:
            self.attn = None
        self.heads = nn.ModuleList(nn.Conv2d(c, 1, 1) for _ in range(4))
        self.gated = gated
        # optional skip enhancement on the 1/16, 1/8, 1/4 fused features
        if skip == "csc":
            self.skip = nn.ModuleList(CenterSurroundContrast(c) for _ in range(3))
        elif skip == "sa":
            self.skip = nn.ModuleList(SpatialAttentionControl(c) for _ in range(3))
        else:
            self.skip = None

    def encode_mobile(self, x):
        feats = []
        for i, layer in enumerate(self.mobile):
            x = layer(x)
            if i in MOBILE_TAPS:
                feats.append(x)
        return feats

    def forward(self, x):
        size = x.shape[-2:]
        hl = highlight_prior(x) if self.gated else None
        m = self.encode_mobile(x)
        s = list(self.swin(x).values())
        f = [self.fusions[i](m[i], s[i], hl) for i in range(4)]   # 1/4, 1/8, 1/16, 1/32

        d = f[3]
        preds = [self.heads[0](d)]
        for j, skip in enumerate([f[2], f[1], f[0]]):
            if self.skip is not None:
                skip = self.skip[j](skip)
            d = F.interpolate(d, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            d = self.dec[j](torch.cat([d, skip], 1))
            prior = F.interpolate(preds[-1], size=d.shape[-2:], mode="bilinear", align_corners=False)
            if self.attn is not None:
                d = self.attn[j](d, prior)
            preds.append(self.heads[j + 1](d) + prior)      # residual refinement of the coarse map
        outs = [F.interpolate(p, size=size, mode="bilinear", align_corners=False) for p in preds]
        return outs[::-1] if self.training else outs[-1]     # training: finest first, all stages


def structure_loss(logits, mask):
    """PraNet structure loss: boundary-weighted BCE + weighted IoU."""
    weit = 1 + 5 * torch.abs(F.avg_pool2d(mask, 31, stride=1, padding=15) - mask)
    wbce = F.binary_cross_entropy_with_logits(logits, mask, reduction="none")
    wbce = (weit * wbce).sum((2, 3)) / weit.sum((2, 3))
    p = torch.sigmoid(logits)
    inter = ((p * mask) * weit).sum((2, 3))
    union = ((p + mask) * weit).sum((2, 3))
    wiou = 1 - (inter + 1) / (union - inter + 1)
    return (wbce + wiou).mean()


def deep_supervision_loss(outputs, mask):
    if isinstance(outputs, torch.Tensor):
        return structure_loss(outputs, mask)
    return sum(structure_loss(o, mask) for o in outputs)
