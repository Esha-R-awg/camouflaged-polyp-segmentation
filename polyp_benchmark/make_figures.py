"""
Qualitative figure for the paper: image, ground truth and predictions of several models.

Rows are chosen by fixed rules from the reference model's per-image results (no hand-picking):
  1. Kvasir (seen hospital): image whose Dice is closest to the Kvasir median
  2. low-contrast polyp from an unseen hospital: closest to that subset's median
  3. small polyp from an unseen hospital: closest to that subset's median
  4. polyp with specular highlights from an unseen hospital: closest to that subset's median
  5. a miss (reference Dice < 0.1) from an unseen hospital: median polyp size among misses

    python polyp_benchmark/make_figures.py --data-root DATA --runs RUNS_DIR --out FIG_DIR \
        --reference camo_base_s42 --models hybrid_s42 yolo26s_seg_s42 camo_base_s42
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import UNSEEN_SETS, eval_transform, read_image, read_mask  # noqa: E402
from model_zoo import build_model, MODEL_INPUT_SIZE  # noqa: E402

LABELS = {"hybrid": "Original hybrid", "camo_base": "Ours", "camo_base_aug": "Ours + aug"}


def closest_to_median(df):
    med = df["mDice"].median()
    return df.iloc[(df["mDice"] - med).abs().argsort().iloc[0]]


def pick_rows(ref):
    """Each row uses a different image: images already chosen are excluded from later rows."""
    unseen = ref[ref.dataset.isin(UNSEEN_SETS)]
    used = set()

    def take(df):
        df = df[~df.image.isin(used)]
        if not len(df):
            return None
        row = closest_to_median(df)
        used.add(row.image)
        return row

    rows = [("Seen hospital (Kvasir)", take(ref[ref.dataset == "Kvasir"])),
            ("Low contrast (unseen)", take(unseen[unseen.low_contrast])),
            ("Small polyp (unseen)", take(unseen[unseen.small])),
            ("Highlights (unseen)", take(unseen[unseen.highlight]))]
    miss = unseen[(unseen.mDice < 0.1) & ~unseen.image.isin(used)]
    if len(miss):
        rows.append(("Missed (unseen)",
                     miss.iloc[(miss["area_frac"] - miss["area_frac"].median()).abs().argsort().iloc[0]]))
    return [(t, r) for t, r in rows if r is not None]


def predictor(run_dir):
    cfg = json.loads((run_dir / "config.json").read_text())
    name = cfg["model"]
    if name.startswith("yolo26"):
        from ultralytics import YOLO
        from yolo_baseline import predict_prob
        model = YOLO(str(run_dir / "train" / "weights" / "best.pt"))
        return "YOLO26s-seg", lambda rgb: predict_prob(model, rgb, cfg.get("imgsz", 352))
    net = build_model(name, pretrained=False)
    net.load_state_dict(torch.load(run_dir / "best.pth", map_location="cpu"))
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net.to(dev).eval()
    tf = eval_transform(MODEL_INPUT_SIZE[name])

    @torch.no_grad()
    def run(rgb):
        x = tf(image=rgb)["image"].unsqueeze(0).to(dev)
        y = F.interpolate(net(x).float(), size=rgb.shape[:2], mode="bilinear", align_corners=False)
        return torch.sigmoid(y)[0, 0].cpu().numpy()
    return LABELS.get(name, name), run


def dice(p, g):
    b = p >= 0.5
    return (2 * (b & g).sum() + 1e-6) / (b.sum() + g.sum() + 1e-6)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--reference", default="camo_base_s42")
    ap.add_argument("--models", nargs="+", default=["hybrid_s42", "yolo26s_seg_s42", "camo_base_s42"])
    args = ap.parse_args()
    runs, out = Path(args.runs), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    ref = pd.read_csv(runs / args.reference / "per_image.csv")
    rows = pick_rows(ref)
    preds = [predictor(runs / m) for m in args.models if (runs / m).exists()]
    cols = 2 + len(preds)
    fig, axes = plt.subplots(len(rows), cols, figsize=(2.1 * cols, 2.0 * len(rows)))
    chosen = []
    for r, (title, row) in enumerate(rows):
        folder = Path(args.data_root) / "TestDataset" / row.dataset
        img_p = next((folder / d / row.image for d in ("images", "image") if (folder / d / row.image).exists()))
        msk_p = next(p for d in ("masks", "mask") for p in (folder / d).glob(Path(row.image).stem + ".*"))
        rgb, gt = read_image(img_p), read_mask(msk_p).astype(bool)
        panels = [("Image", rgb, None), ("Ground truth", gt, None)]
        for label, fn in preds:
            p = fn(rgb)
            panels.append((label, p >= 0.5, dice(p, gt)))
        for c, (label, im, d) in enumerate(panels):
            ax = axes[r, c]
            ax.imshow(im, cmap=None if im.ndim == 3 else "gray")
            ax.set_xticks([]); ax.set_yticks([])
            if r == 0:
                ax.set_title(label, fontsize=9)
            if d is not None:
                ax.text(0.03, 0.05, f"Dice {d:.2f}", transform=ax.transAxes, fontsize=7, color="yellow",
                        bbox=dict(facecolor="black", alpha=0.5, pad=1, lw=0))
        axes[r, 0].set_ylabel(title, fontsize=8)
        chosen.append({"row": title, "dataset": row.dataset, "image": row.image})
    plt.tight_layout()
    fig.savefig(out / "qualitative.png", dpi=300)
    fig.savefig(out / "qualitative.pdf")
    (out / "qualitative_rows.json").write_text(json.dumps(chosen, indent=1))
    print("saved", out / "qualitative.png", chosen)


if __name__ == "__main__":
    main()
