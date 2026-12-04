"""
Check the PraNet-format polyp data before spending any GPU time.

    python polyp_benchmark/check_data.py --data-root /kaggle/input/<pranet-data>

Checks: folder layout, image/mask pairing, image counts against the standard
protocol, mask values (must be two-valued), empty masks, unreadable files, and
exact duplicate images between the training set and the test sets (leakage).
"""

import argparse
import hashlib
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import EXPECTED_COUNTS, TEST_SETS, list_pairs  # noqa: E402


def md5(path):
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def check_folder(name, folder):
    pairs = list_pairs(folder)
    problems = []
    raw_values = set()
    for img_p, msk_p in pairs:
        img = cv2.imread(str(img_p))
        m = cv2.imread(str(msk_p), cv2.IMREAD_GRAYSCALE)
        if img is None or m is None:
            problems.append(f"unreadable: {img_p.name}")
            continue
        if img.shape[:2] != m.shape[:2]:
            problems.append(f"size mismatch: {img_p.name} {img.shape[:2]} vs {m.shape[:2]}")
        u = np.unique(m)
        raw_values.update(u.tolist()[:3] + u.tolist()[-3:])
        if (m > 127).sum() == 0:
            problems.append(f"empty mask: {msk_p.name}")
    exp = EXPECTED_COUNTS.get(name)
    status = "OK" if exp is None or exp == len(pairs) else f"EXPECTED {exp}"
    if status != "OK":
        problems.append(f"{len(pairs)} pairs, standard protocol has {exp}")
    vals = sorted(raw_values)
    print(f"{name:18s} {len(pairs):5d} pairs  [{status}]  mask values seen: "
          f"{vals[:4]}{' ...' if len(vals) > 4 else ''}")
    if len(vals) > 2:
        print("    note: masks are not strictly two-valued (JPEG/resize noise); "
              "they will be binarised at 127, which is the standard practice")
    for p in problems[:10]:
        print("    PROBLEM:", p)
    return pairs, len(problems)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    root = Path(ap.parse_args().data_root)
    total_problems = 0
    train_pairs, n = check_folder("TrainDataset", root / "TrainDataset")
    total_problems += n
    train_hashes = {md5(p[0]) for p in train_pairs}
    for ds in TEST_SETS:
        folder = root / "TestDataset" / ds
        if not folder.exists():
            print(f"{ds:18s} MISSING at {folder}")
            total_problems += 1
            continue
        pairs, n = check_folder(ds, folder)
        total_problems += n
        leaked = [p[0].name for p in pairs if md5(p[0]) in train_hashes]
        if leaked:
            print(f"    LEAKAGE: {len(leaked)} test images also in TrainDataset, e.g. {leaked[:3]}")
            total_problems += 1
    print("\nAll checks passed." if total_problems == 0 else f"\n{total_problems} problem(s) found.")


if __name__ == "__main__":
    main()
