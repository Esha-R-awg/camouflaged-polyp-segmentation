"""
Failure-mode attributes for each test image (computed from image + ground truth only).

All rules are fixed BEFORE any model is trained, so the subsets cannot be
tuned to make a model look good. Raw values are saved as well, so any
threshold can be reported or changed transparently.

Attributes are computed at a fixed working resolution (352 x 352) so that the
ring width and highlight zone mean the same thing for every dataset.

  contrast_dE      CIELAB colour difference (Delta E, CIE76) between the mean
                   colour of the polyp and the mean colour of a RING_PX-wide
                   ring of mucosa around it. Lower = better camouflaged.
  highlight_frac   fraction of pixels in the polyp + HL_ZONE_PX surrounding zone
                   that are specular highlights (V >= HL_V and S <= HL_S in HSV).
  area_frac        polyp area / image area.

Subsets:
  low_contrast     contrast_dE in the lowest third over ALL test images pooled
  highlight        highlight_frac >= HL_MIN_FRAC
  small            area_frac < SMALL_AREA
"""

import cv2
import numpy as np

WORK_SIZE = 352
RING_PX = 15
HL_ZONE_PX = 10
HL_V = 230          # out of 255
HL_S = 40           # out of 255
HL_MIN_FRAC = 0.005
SMALL_AREA = 0.02


def _disk(r):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def highlight_map(rgb):
    """Parameter-free specular highlight prior (same rule Module 2 will use)."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    return ((hsv[..., 2] >= HL_V) & (hsv[..., 1] <= HL_S)).astype(np.uint8)


def compute_attributes(rgb, mask):
    """rgb: HxWx3 uint8 RGB, mask: HxW 0/1. Returns a dict of raw attributes."""
    rgb = cv2.resize(rgb, (WORK_SIZE, WORK_SIZE), interpolation=cv2.INTER_AREA)
    m = cv2.resize(mask.astype(np.uint8), (WORK_SIZE, WORK_SIZE),
                   interpolation=cv2.INTER_NEAREST)
    area_frac = float(m.mean())
    out = {"area_frac": area_frac, "contrast_dE": np.nan, "highlight_frac": np.nan}
    if m.sum() == 0:
        return out

    # Ring of surrounding mucosa, excluding highlights so they do not inflate contrast
    hl = highlight_map(rgb)
    ring = (cv2.dilate(m, _disk(RING_PX)) > 0) & (m == 0) & (hl == 0)
    inside = (m > 0) & (hl == 0)
    if ring.sum() > 0 and inside.sum() > 0:
        lab = cv2.cvtColor(rgb.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)
        d = lab[inside].mean(0) - lab[ring].mean(0)
        out["contrast_dE"] = float(np.sqrt((d ** 2).sum()))

    zone = cv2.dilate(m, _disk(HL_ZONE_PX)) > 0
    out["highlight_frac"] = float(hl[zone].mean())
    return out


def assign_subsets(df):
    """Add boolean subset columns to a per-image DataFrame (pooled over all test sets)."""
    thr = df["contrast_dE"].quantile(1 / 3)
    df["low_contrast"] = df["contrast_dE"] <= thr
    df["highlight"] = df["highlight_frac"] >= HL_MIN_FRAC
    df["small"] = df["area_frac"] < SMALL_AREA
    return df, float(thr)
