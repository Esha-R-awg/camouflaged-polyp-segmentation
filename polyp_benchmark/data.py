"""
Polyp datasets in the standard PraNet layout.

Expected folder structure (the official PraNet release):

    <root>/TrainDataset/image/*.png        (1450 images: 900 Kvasir + 550 ClinicDB)
    <root>/TrainDataset/mask/*.png
    <root>/TestDataset/Kvasir/images, masks              (100)
    <root>/TestDataset/CVC-ClinicDB/images, masks        (62)
    <root>/TestDataset/CVC-ColonDB/images, masks         (380, unseen)
    <root>/TestDataset/ETIS-LaribPolypDB/images, masks   (196, unseen)
    <root>/TestDataset/CVC-300/images, masks             (60, unseen)

Folder names "image"/"images" and "mask"/"masks" are both accepted.
Masks are always binarised (> 127 -> 1), so 0/255, 0/1 and JPEG-noisy masks
all give the same clean target.
"""

import json
import random
from pathlib import Path

import cv2
import numpy as np
import albumentations as A
from albumentations.pytorch import ToTensorV2
from torch.utils.data import Dataset

IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

TEST_SETS = ["Kvasir", "CVC-ClinicDB", "CVC-ColonDB", "ETIS-LaribPolypDB", "CVC-300"]
SEEN_SETS = ["Kvasir", "CVC-ClinicDB"]
UNSEEN_SETS = ["CVC-ColonDB", "ETIS-LaribPolypDB", "CVC-300"]
EXPECTED_COUNTS = {
    "TrainDataset": 1450,
    "Kvasir": 100,
    "CVC-ClinicDB": 62,
    "CVC-ColonDB": 380,
    "ETIS-LaribPolypDB": 196,
    "CVC-300": 60,
}


def _find_dir(folder: Path, names):
    for n in names:
        if (folder / n).is_dir():
            return folder / n
    raise FileNotFoundError(f"None of {names} found inside {folder}")


def list_pairs(folder):
    """Return sorted (image_path, mask_path) pairs, matched by file stem."""
    folder = Path(folder)
    img_dir = _find_dir(folder, ["images", "image", "Images", "Image"])
    msk_dir = _find_dir(folder, ["masks", "mask", "Masks", "GT", "Ground_Truth"])
    masks = {p.stem: p for p in msk_dir.iterdir() if p.suffix.lower() in IMG_EXTS}
    pairs, missing = [], []
    for p in sorted(img_dir.iterdir()):
        if p.suffix.lower() not in IMG_EXTS:
            continue
        if p.stem in masks:
            pairs.append((p, masks[p.stem]))
        else:
            missing.append(p.name)
    if missing:
        raise RuntimeError(f"{len(missing)} images in {img_dir} have no mask, e.g. {missing[:5]}")
    return pairs


def read_image(path):
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise IOError(f"Cannot read image {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def read_mask(path):
    m = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if m is None:
        raise IOError(f"Cannot read mask {path}")
    return (m > 127).astype(np.uint8)


def make_split(train_root, val_fraction, seed, out_file):
    """Fixed, saved train/val split of the PraNet training set.

    The validation part is used only to pick the best epoch.
    The five test sets are never seen during training or model selection.
    """
    pairs = list_pairs(Path(train_root))
    names = [p[0].name for p in pairs]
    rng = random.Random(seed)
    shuffled = names[:]
    rng.shuffle(shuffled)
    n_val = int(round(len(names) * val_fraction))
    split = {"seed": seed, "val_fraction": val_fraction,
             "val": sorted(shuffled[:n_val]), "train": sorted(shuffled[n_val:])}
    Path(out_file).write_text(json.dumps(split, indent=1))
    return split


def train_transform(size):
    return A.Compose([
        A.Resize(size, size),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1, hue=0.02, p=0.5),
        A.Normalize(),
        ToTensorV2(),
    ])


def _make(cls, new_kwargs, old_kwargs):
    """Build an albumentations transform with the v2 argument names, falling back to v1 names."""
    try:
        return cls(**new_kwargs)
    except TypeError:
        return cls(**old_kwargs)


def strong_train_transform(size):
    """Geometric augmentation as in train_transform, plus photometric and acquisition changes
    that imitate other hospitals' endoscopes: colour, brightness, gamma, blur, noise, JPEG."""
    return A.Compose([
        A.Resize(size, size),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        A.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.3, hue=0.05, p=0.8),
        A.RandomGamma(gamma_limit=(70, 150), p=0.5),
        A.OneOf([A.GaussianBlur(blur_limit=(3, 7)), A.MotionBlur(blur_limit=7)], p=0.3),
        _make(A.GaussNoise, dict(std_range=(0.01, 0.05), p=0.2), dict(var_limit=(5.0, 30.0), p=0.2)),
        _make(A.ImageCompression, dict(quality_range=(40, 100), p=0.3),
              dict(quality_lower=40, quality_upper=100, p=0.3)),
        A.Normalize(),
        ToTensorV2(),
    ])


def eval_transform(size):
    return A.Compose([A.Resize(size, size), A.Normalize(), ToTensorV2()])


class PolypDataset(Dataset):
    """Returns (image_tensor, mask_tensor[1,H,W] float 0/1, name)."""

    def __init__(self, pairs, transform):
        self.pairs = list(pairs)
        self.transform = transform

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, i):
        img_p, msk_p = self.pairs[i]
        out = self.transform(image=read_image(img_p), mask=read_mask(msk_p))
        return out["image"], out["mask"].unsqueeze(0).float(), img_p.name


def build_train_val(data_root, split, size, aug="default"):
    pairs = list_pairs(Path(data_root) / "TrainDataset")
    by_name = {p[0].name: p for p in pairs}
    train_pairs = [by_name[n] for n in split["train"]]
    val_pairs = [by_name[n] for n in split["val"]]
    tf = strong_train_transform(size) if aug == "strong" else train_transform(size)
    return (PolypDataset(train_pairs, tf),
            PolypDataset(val_pairs, eval_transform(size)))
