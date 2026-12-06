"""
Train a polyp segmentation model under the PraNet protocol.

  * training data  : TrainDataset (900 Kvasir + 550 ClinicDB)
  * model selection: a fixed 10% validation split of TrainDataset (saved to splits.json)
  * test sets      : never touched here (see evaluate.py)

Example (Kaggle):
    python polyp_benchmark/train.py --data-root /kaggle/input/<pranet-data> \
        --model camo_full --epochs 50 --seed 42 --out runs/camo_full_s42

Models: hybrid (old baseline), camo_base, camo_se, camo_mcca, camo_hgf, camo_full,
camo_base448, camo_sa448, camo_csc448.
"""

import argparse
import csv
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import build_train_val, make_split          # noqa: E402
from model_zoo import build_model, build_loss, augmentation, MODEL_INPUT_SIZE  # noqa: E402


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def seed_worker(worker_id):
    s = torch.initial_seed() % 2 ** 32
    np.random.seed(s)
    random.seed(s)


@torch.no_grad()
def per_image_dice(logits, masks, eps=1e-6):
    """Mean Dice over images (the 'mDice' used in polyp papers), threshold 0.5."""
    p = (torch.sigmoid(logits) > 0.5).float().flatten(1)
    g = masks.flatten(1)
    inter = (p * g).sum(1)
    return ((2 * inter + eps) / (p.sum(1) + g.sum(1) + eps)).tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--model", default="hybrid")
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--val-fraction", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--no-pretrained", action="store_true", help="smoke tests only")
    ap.add_argument("--limit", type=int, default=0, help="use only N train/val images (smoke tests)")
    ap.add_argument("--gpus", type=int, default=0,
                    help="GPUs to use; 0 = automatic (both for 448 inputs, one for 224)")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    size = MODEL_INPUT_SIZE[args.model]
    print(f"device={device}  model={args.model}  input={size}x{size}")

    split = make_split(Path(args.data_root) / "TrainDataset", args.val_fraction, args.seed,
                       out / "splits.json")
    aug = augmentation(args.model)
    train_ds, val_ds = build_train_val(args.data_root, split, size, aug)
    print(f"augmentation: {aug}")
    if args.limit:
        train_ds.pairs, val_ds.pairs = train_ds.pairs[:args.limit], val_ds.pairs[:args.limit]
    print(f"train={len(train_ds)}  val={len(val_ds)}  (test sets untouched)")

    g = torch.Generator().manual_seed(args.seed)
    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True,
                          num_workers=args.workers, pin_memory=True,
                          worker_init_fn=seed_worker, generator=g)
    val_dl = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.workers, pin_memory=True)

    net = build_model(args.model, pretrained=not args.no_pretrained).to(device)
    n_params = sum(p.numel() for p in net.parameters())
    # use both GPUs on Kaggle "T4 x2" (the batch is split between them)
    n_gpu = args.gpus or (2 if size > 224 else 1)
    n_gpu = min(n_gpu, torch.cuda.device_count())
    model = torch.nn.DataParallel(net, device_ids=list(range(n_gpu))) if n_gpu > 1 else net
    print(f"GPUs used: {max(1, n_gpu)}")
    print(f"parameters: {n_params / 1e6:.2f} M")

    criterion = build_loss(args.model)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=args.lr * 0.01)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    cfg = vars(args) | {"input_size": size, "params": n_params, "augmentation": aug, "gpus_used": max(1, n_gpu),
                        "torch": torch.__version__, "device": str(device)}
    (out / "config.json").write_text(json.dumps(cfg, indent=1))

    best_dice, best_epoch = -1.0, -1
    with open(out / "history.csv", "w", newline="") as f:
        csv.writer(f).writerow(["epoch", "lr", "train_loss", "val_loss", "val_mdice", "seconds"])

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        tr_loss, n = 0.0, 0
        for img, msk, _ in train_dl:
            img, msk = img.to(device, non_blocking=True), msk.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                loss = criterion(model(img), msk)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tr_loss += loss.item() * img.size(0)
            n += img.size(0)
        sched.step()

        model.eval()
        va_loss, dices, m = 0.0, [], 0
        with torch.no_grad():
            for img, msk, _ in val_dl:
                img, msk = img.to(device), msk.to(device)
                logits = model(img).float()
                va_loss += criterion(logits, msk).item() * img.size(0)
                m += img.size(0)
                dices += per_image_dice(logits, msk)
        val_mdice = float(np.mean(dices))
        secs = time.time() - t0
        lr = opt.param_groups[0]["lr"]
        with open(out / "history.csv", "a", newline="") as f:
            csv.writer(f).writerow([epoch, f"{lr:.2e}", f"{tr_loss / n:.4f}",
                                    f"{va_loss / m:.4f}", f"{val_mdice:.4f}", f"{secs:.1f}"])
        flag = ""
        if val_mdice > best_dice:
            best_dice, best_epoch = val_mdice, epoch
            torch.save(net.state_dict(), out / "best.pth")
            flag = "  <- best"
        print(f"epoch {epoch:3d}/{args.epochs}  train_loss {tr_loss / n:.4f}  "
              f"val_loss {va_loss / m:.4f}  val_mDice {val_mdice:.4f}  {secs:.0f}s{flag}")

    torch.save(net.state_dict(), out / "last.pth")
    (out / "best.json").write_text(json.dumps({"best_epoch": best_epoch, "val_mdice": best_dice}))
    print(f"done. best val mDice {best_dice:.4f} at epoch {best_epoch}. Saved to {out}")


if __name__ == "__main__":
    main()
