"""
Evaluate a trained model on the five standard polyp test sets, plus failure-mode subsets.

Outputs (in --run, next to best.pth):
  per_image.csv     one row per test image: metrics + attributes + subset flags
  summary.csv       mean metrics per test set, seen / unseen averages, and per subset
  efficiency.json   parameters, GMACs (thop) and FPS at batch size 1
  preds/<set>/*.png predicted probability maps at original resolution (with --save-preds)

Metrics: mDice, mIoU (threshold 0.5, mean over images), S-measure (Sa),
mean E-measure (Em), weighted F-measure (wFb), MAE. Sa / Em / wFb / MAE come from
the py-sod-metrics package that COD and polyp papers use.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import TEST_SETS, SEEN_SETS, UNSEEN_SETS, list_pairs, read_image, read_mask, eval_transform  # noqa: E402
from attributes import compute_attributes, assign_subsets                                            # noqa: E402
from model_zoo import build_model, MODEL_INPUT_SIZE                                                  # noqa: E402

import py_sod_metrics as sod  # noqa: E402

METRICS = ["mDice", "mIoU", "Sa", "Em", "wFb", "MAE"]


def image_metrics(prob_u8, gt01):
    """prob_u8: HxW uint8 0..255 probability map; gt01: HxW 0/1."""
    gt_u8 = (gt01 * 255).astype(np.uint8)
    pred_bin = prob_u8 >= 128
    g = gt01.astype(bool)
    inter = np.logical_and(pred_bin, g).sum()
    psum, gsum = pred_bin.sum(), g.sum()
    union = np.logical_or(pred_bin, g).sum()
    eps = 1e-6
    sm, em, wfm, mae = sod.Smeasure(), sod.Emeasure(), sod.WeightedFmeasure(), sod.MAE()
    for m in (sm, em, wfm, mae):
        m.step(pred=prob_u8, gt=gt_u8)
    return {
        "mDice": float((2 * inter + eps) / (psum + gsum + eps)),
        "mIoU": float((inter + eps) / (union + eps)),
        "Sa": float(sm.get_results()["sm"]),
        "Em": float(em.get_results()["em"]["curve"].mean()),
        "wFb": float(wfm.get_results()["wfm"]),
        "MAE": float(mae.get_results()["mae"]),
    }


@torch.no_grad()
def efficiency(model, size, device, n_warm=20, n_iter=100):
    x = torch.randn(1, 3, size, size, device=device)
    info = {"params_M": sum(p.numel() for p in model.parameters()) / 1e6}
    try:
        from thop import profile
        import copy
        macs, _ = profile(copy.deepcopy(model), inputs=(x,), verbose=False)
        info["GMACs"] = macs / 1e9
    except Exception as e:  # thop missing or unsupported layer
        info["GMACs"] = None
        info["GMACs_error"] = str(e)[:200]
    for _ in range(n_warm):
        model(x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(n_iter):
        model(x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    info["FPS_batch1"] = n_iter / (time.time() - t0)
    info["device"] = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--run", required=True, help="folder with best.pth and config.json")
    ap.add_argument("--weights", default="best.pth")
    ap.add_argument("--save-preds", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="N images per test set (smoke tests)")
    args = ap.parse_args()

    run = Path(args.run)
    cfg = json.loads((run / "config.json").read_text())
    name = cfg["model"]
    size = MODEL_INPUT_SIZE[name]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = build_model(name, pretrained=False)
    model.load_state_dict(torch.load(run / args.weights, map_location="cpu"))
    model.to(device).eval()
    tf = eval_transform(size)

    rows = []
    for ds in TEST_SETS:
        folder = Path(args.data_root) / "TestDataset" / ds
        if not folder.exists():
            print(f"[skip] {folder} not found")
            continue
        pairs = list_pairs(folder)
        if args.limit:
            pairs = pairs[:args.limit]
        if args.save_preds:
            (run / "preds" / ds).mkdir(parents=True, exist_ok=True)
        for img_p, msk_p in pairs:
            rgb, gt = read_image(img_p), read_mask(msk_p)
            x = tf(image=rgb)["image"].unsqueeze(0).to(device)
            with torch.no_grad():
                logit = model(x).float()
                prob = torch.sigmoid(F.interpolate(logit, size=gt.shape, mode="bilinear",
                                                   align_corners=False))[0, 0].cpu().numpy()
            prob_u8 = np.clip(prob * 255 + 0.5, 0, 255).astype(np.uint8)
            if args.save_preds:
                cv2.imwrite(str(run / "preds" / ds / (img_p.stem + ".png")), prob_u8)
            rows.append({"dataset": ds, "image": img_p.name,
                         **image_metrics(prob_u8, gt), **compute_attributes(rgb, gt)})
        print(f"{ds:18s} {len(pairs):4d} images done")

    df = pd.DataFrame(rows)
    df, thr = assign_subsets(df)
    df.to_csv(run / "per_image.csv", index=False)

    groups = {}
    for ds in TEST_SETS:
        if (df.dataset == ds).any():
            groups[ds] = df[df.dataset == ds]
    groups["Seen (Kvasir+ClinicDB)"] = df[df.dataset.isin(SEEN_SETS)]
    groups["Unseen (ColonDB+ETIS+CVC-300)"] = df[df.dataset.isin(UNSEEN_SETS)]
    groups["All test images"] = df
    for col in ["low_contrast", "highlight", "small"]:
        groups[f"Subset: {col}"] = df[df[col]]
        groups[f"Subset: not {col}"] = df[~df[col]]

    summary = []
    for g, d in groups.items():
        if len(d) == 0:
            continue
        summary.append({"group": g, "n": len(d), **{m: round(d[m].mean(), 4) for m in METRICS}})
    summary = pd.DataFrame(summary)
    summary.to_csv(run / "summary.csv", index=False)

    eff = efficiency(model, size, device)
    eff["low_contrast_dE_threshold"] = thr
    (run / "efficiency.json").write_text(json.dumps(eff, indent=1))

    pd.set_option("display.width", 160)
    print("\n" + summary.to_string(index=False))
    print("\n" + json.dumps(eff, indent=1))


if __name__ == "__main__":
    main()
