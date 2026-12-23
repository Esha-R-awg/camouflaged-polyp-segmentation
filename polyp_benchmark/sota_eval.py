"""
Score published methods from their authors' released prediction maps, with exactly our protocol:
the same test images and ground truth, metrics, failure-mode subsets and miss rate.
No retraining is involved, so each method is evaluated as its authors trained it.

The maps archives are laid out differently by different authors. This script searches the
extracted folders for directories named after the five test sets, and takes the method name
from the nearest parent folder that is not a generic name (results, maps, ...).

    python polyp_benchmark/sota_eval.py --data-root DATA --maps MAPS_DIR --out runs_published

Writes runs_published/<method>_published/{per_image.csv, summary.csv, efficiency.json, config.json},
the same files as evaluate.py, so aggregate.py can include them directly.
"""

import argparse
import json
import re
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import TEST_SETS, SEEN_SETS, UNSEEN_SETS, IMG_EXTS, list_pairs, read_image, read_mask  # noqa: E402
from attributes import compute_attributes, assign_subsets                                         # noqa: E402
from evaluate import image_metrics, METRICS                                                       # noqa: E402

ALIASES = {
    "Kvasir": ["kvasir", "kvasir-seg"],
    "CVC-ClinicDB": ["cvc-clinicdb", "clinicdb", "cvc-612"],
    "CVC-ColonDB": ["cvc-colondb", "colondb"],
    "ETIS-LaribPolypDB": ["etis-laribpolypdb", "etis", "etis-larib"],
    "CVC-300": ["cvc-300", "endoscene", "cvc-endoscenestill"],
}
GENERIC = {"results", "result", "maps", "map", "pred", "preds", "prediction", "predictions",
           "testdataset", "test", "image-level", "image_level", "res", "output", "outputs", "data"}


def norm(s):
    return re.sub(r"[\s_]+", "-", s.strip().lower())


def method_name(dataset_dir, root):
    for parent in dataset_dir.parents:
        if parent == root.parent:
            break
        if norm(parent.name) not in GENERIC and parent != dataset_dir:
            return parent.name
    return root.name


def discover(root):
    """{method: {test_set: folder}} for every folder named like a test set.
    If the same method name appears in more than one released archive (top-level folder),
    each copy is kept and labelled with its archive, e.g. "PraNet [pranet_release]"."""
    hits = []
    for d in root.rglob("*"):
        if not d.is_dir() or "__MACOSX" in d.parts:
            continue
        for ds, names in ALIASES.items():
            if norm(d.name) in names and any(p.suffix.lower() in IMG_EXTS for p in d.iterdir()):
                release = d.relative_to(root).parts[0]
                hits.append((method_name(d, root), release, ds, d))
    releases = {}
    for m, rel, _, _ in hits:
        releases.setdefault(m, set()).add(rel)
    found = {}
    for m, rel, ds, d in hits:
        key = f"{m} [{rel}]" if len(releases[m]) > 1 else m
        found.setdefault(key, {})[ds] = d
    return found


def load_pred(folder, stem, shape):
    for p in folder.iterdir():
        if p.stem == stem and p.suffix.lower() in IMG_EXTS:
            m = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
            if m is None:
                return None
            if m.shape != shape:
                m = cv2.resize(m, (shape[1], shape[0]), interpolation=cv2.INTER_LINEAR)
            return m
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--maps", required=True, help="folder with the extracted prediction maps")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    root, out = Path(args.maps).resolve(), Path(args.out)
    found = discover(root)
    if not found:
        raise SystemExit(f"No folders named after the test sets were found under {root}")
    print("found:", {m: sorted(v) for m, v in found.items()})

    for method, sets in sorted(found.items()):
        rows, missing = [], 0
        for ds in TEST_SETS:
            if ds not in sets:
                continue
            for img_p, msk_p in list_pairs(Path(args.data_root) / "TestDataset" / ds):
                gt = read_mask(msk_p)
                pred = load_pred(sets[ds], img_p.stem, gt.shape)
                if pred is None:
                    missing += 1
                    continue
                rows.append({"dataset": ds, "image": img_p.name, **image_metrics(pred, gt),
                             **compute_attributes(read_image(img_p), gt)})
        if not rows:
            continue
        df, thr = assign_subsets(pd.DataFrame(rows))
        tag = re.sub(r"[^A-Za-z0-9]+", "_", method.replace("+", "plus")).strip("_")
        run = out / f"{tag}_published"
        run.mkdir(parents=True, exist_ok=True)
        df.to_csv(run / "per_image.csv", index=False)
        groups = {ds: df[df.dataset == ds] for ds in TEST_SETS}
        groups["Seen (Kvasir+ClinicDB)"] = df[df.dataset.isin(SEEN_SETS)]
        groups["Unseen (ColonDB+ETIS+CVC-300)"] = df[df.dataset.isin(UNSEEN_SETS)]
        groups["All test images"] = df
        for col in ["low_contrast", "highlight", "small"]:
            groups[f"Subset: {col}"] = df[df[col]]
            groups[f"Subset: not {col}"] = df[~df[col]]
        pd.DataFrame([{"group": g, "n": len(d), **{m: round(d[m].mean(), 4) for m in METRICS}}
                      for g, d in groups.items() if len(d)]).to_csv(run / "summary.csv", index=False)
        (run / "efficiency.json").write_text(json.dumps({"params_M": None, "GMACs": None,
                                                         "FPS_batch1": None, "device": "published maps",
                                                         "low_contrast_dE_threshold": thr}))
        (run / "config.json").write_text(json.dumps({"model": f"{method} (published maps)", "seed": None,
                                                     "source_folders": {k: str(v) for k, v in sets.items()}}))
        print(f"{method:25s} {len(df):4d} images scored, {missing} without a map, "
              f"unseen mDice {groups['Unseen (ColonDB+ETIS+CVC-300)'].mDice.mean():.3f}, "
              f"missed {(df.mDice < 0.1).mean():.3f}")


if __name__ == "__main__":
    main()
