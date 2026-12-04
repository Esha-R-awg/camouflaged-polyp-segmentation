"""
YOLO26-seg baseline (single-shot, real-time) under the same protocol and metrics.

  1. converts TrainDataset masks to YOLO polygon labels, with the SAME train/val split
     as the other models (reads splits.json from a finished run)
  2. fine-tunes yolo26<size>-seg from COCO weights
  3. predicts every test image, turns instance masks into one probability map
     (pixel-wise max of mask x confidence), and evaluates with evaluate.py's metrics

    python polyp_benchmark/yolo_baseline.py --data-root DATA --split runs/camo_full_s42/splits.json \
        --out runs/yolo26s_seg --size s --epochs 100
"""

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import TEST_SETS, SEEN_SETS, UNSEEN_SETS, list_pairs, read_image, read_mask  # noqa: E402
from attributes import compute_attributes, assign_subsets                              # noqa: E402
from evaluate import image_metrics, METRICS                                            # noqa: E402


def mask_to_polygons(mask01, min_area=20):
    h, w = mask01.shape
    cnts, _ = cv2.findContours(mask01.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    lines = []
    for c in cnts:
        if cv2.contourArea(c) < min_area or len(c) < 3:
            continue
        pts = c.reshape(-1, 2).astype(np.float32) / np.array([w, h], np.float32)
        lines.append("0 " + " ".join(f"{v:.6f}" for v in pts.flatten()))
    return lines


def build_yolo_dataset(data_root, split, work):
    pairs = {p[0].name: p for p in list_pairs(Path(data_root) / "TrainDataset")}
    for part in ("train", "val"):
        (work / "images" / part).mkdir(parents=True, exist_ok=True)
        (work / "labels" / part).mkdir(parents=True, exist_ok=True)
        for name in split[part]:
            img_p, msk_p = pairs[name]
            shutil.copy(img_p, work / "images" / part / img_p.name)
            lines = mask_to_polygons(read_mask(msk_p))
            (work / "labels" / part / (img_p.stem + ".txt")).write_text("\n".join(lines))
    yaml = work / "polyp.yaml"
    yaml.write_text(f"path: {work}\ntrain: images/train\nval: images/val\nnames:\n  0: polyp\n")
    return yaml


def predict_prob(model, rgb, imgsz):
    h, w = rgb.shape[:2]
    res = model.predict(rgb[..., ::-1], imgsz=imgsz, conf=0.01, retina_masks=True, verbose=False)[0]
    prob = np.zeros((h, w), np.float32)
    if res.masks is not None:
        ms = res.masks.data.cpu().numpy()
        cf = res.boxes.conf.cpu().numpy()
        for m, c in zip(ms, cf):
            if m.shape != (h, w):
                m = cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR)
            prob = np.maximum(prob, m * c)
    return prob


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--split", required=True, help="splits.json from any finished run")
    ap.add_argument("--out", required=True)
    ap.add_argument("--size", default="s", choices=list("nsmlx"))
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--imgsz", type=int, default=352)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit", type=int, default=0, help="smoke tests")
    args = ap.parse_args()

    from ultralytics import YOLO

    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    split = json.loads(Path(args.split).read_text())
    yaml = build_yolo_dataset(args.data_root, split, out / "yolo_data")

    model = YOLO(f"yolo26{args.size}-seg.pt")
    model.train(data=str(yaml), epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
                seed=args.seed, deterministic=True, project=str(out), name="train",
                exist_ok=True, verbose=False, plots=False)
    best = YOLO(str(out / "train" / "weights" / "best.pt"))

    rows = []
    for ds in TEST_SETS:
        folder = Path(args.data_root) / "TestDataset" / ds
        if not folder.exists():
            continue
        pairs = list_pairs(folder)[: args.limit or None]
        for img_p, msk_p in pairs:
            rgb, gt = read_image(img_p), read_mask(msk_p)
            prob_u8 = np.clip(predict_prob(best, rgb, args.imgsz) * 255 + 0.5, 0, 255).astype(np.uint8)
            rows.append({"dataset": ds, "image": img_p.name,
                         **image_metrics(prob_u8, gt), **compute_attributes(rgb, gt)})
        print(f"{ds:18s} {len(pairs):4d} images done")

    df, thr = assign_subsets(pd.DataFrame(rows))
    df.to_csv(out / "per_image.csv", index=False)
    groups = {ds: df[df.dataset == ds] for ds in TEST_SETS}
    groups["Seen (Kvasir+ClinicDB)"] = df[df.dataset.isin(SEEN_SETS)]
    groups["Unseen (ColonDB+ETIS+CVC-300)"] = df[df.dataset.isin(UNSEEN_SETS)]
    groups["All test images"] = df
    for col in ["low_contrast", "highlight", "small"]:
        groups[f"Subset: {col}"] = df[df[col]]
        groups[f"Subset: not {col}"] = df[~df[col]]
    summary = pd.DataFrame([{"group": g, "n": len(d), **{m: round(d[m].mean(), 4) for m in METRICS}}
                            for g, d in groups.items() if len(d)])
    summary.to_csv(out / "summary.csv", index=False)

    # efficiency at batch 1
    dummy = np.zeros((args.imgsz, args.imgsz, 3), np.uint8)
    for _ in range(10):
        best.predict(dummy, imgsz=args.imgsz, verbose=False)
    t0 = time.time()
    for _ in range(100):
        best.predict(dummy, imgsz=args.imgsz, verbose=False)
    import copy
    import torch
    from thop import profile
    cpu_model = copy.deepcopy(best.model).float().cpu().eval()
    macs = profile(cpu_model, inputs=(torch.zeros(1, 3, args.imgsz, args.imgsz),), verbose=False)[0]
    eff = {"params_M": sum(p.numel() for p in best.model.parameters()) / 1e6,
           "GMACs": macs / 1e9,
           "FPS_batch1": 100 / (time.time() - t0), "low_contrast_dE_threshold": thr}
    eff["device"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    (out / "efficiency.json").write_text(json.dumps(eff, indent=1))
    (out / "config.json").write_text(json.dumps(vars(args) | {"model": f"yolo26{args.size}-seg"}, indent=1))
    print(summary.to_string(index=False))
    print(json.dumps(eff, indent=1))


if __name__ == "__main__":
    main()
