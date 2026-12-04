"""
Collect every finished run under --runs into the tables the paper needs.

    python polyp_benchmark/aggregate.py --runs /kaggle/working/runs --out /kaggle/working/paper_tables

Writes:
  main_table.csv        mDice / mIoU per test set + params, GMACs, FPS   (mean +- std over seeds)
  full_metrics.csv      all six metrics per test set per model
  ablation_table.csv    the camo_* variants: seen, unseen, and the three failure-mode subsets
  significance.csv      paired Wilcoxon signed-rank tests on per-image Dice (same test images)
  all_tables.md         everything above as Markdown, to paste into the chat
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ORDER = ["hybrid", "yolo26n-seg", "yolo26s-seg", "yolo26m-seg",
         "camo_base", "camo_se", "camo_mcca", "camo_hgf", "camo_full"]
SETS = ["Kvasir", "CVC-ClinicDB", "CVC-ColonDB", "ETIS-LaribPolypDB", "CVC-300"]
GROUPS = SETS + ["Seen (Kvasir+ClinicDB)", "Unseen (ColonDB+ETIS+CVC-300)", "All test images"]
METRICS = ["mDice", "mIoU", "Sa", "Em", "wFb", "MAE"]
SUBSETS = ["Subset: low_contrast", "Subset: highlight", "Subset: small"]


def fmt(vals, digits=3):
    vals = [v for v in vals if v is not None and not pd.isna(v)]
    if not vals:
        return ""
    if len(vals) == 1:
        return f"{vals[0]:.{digits}f}"
    return f"{np.mean(vals):.{digits}f} ± {np.std(vals, ddof=1):.{digits}f}"


def load_runs(root):
    runs = []
    for d in sorted(Path(root).iterdir()):
        if not (d / "summary.csv").exists():
            continue
        cfg = json.loads((d / "config.json").read_text())
        runs.append({"dir": d, "model": cfg["model"], "seed": cfg.get("seed"),
                     "summary": pd.read_csv(d / "summary.csv").set_index("group"),
                     "per_image": pd.read_csv(d / "per_image.csv"),
                     "eff": json.loads((d / "efficiency.json").read_text())})
    return runs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    runs = load_runs(args.runs)
    if not runs:
        raise SystemExit(f"No finished runs (with summary.csv) under {args.runs}")
    models = sorted({r["model"] for r in runs}, key=lambda m: ORDER.index(m) if m in ORDER else 99)
    by_model = {m: [r for r in runs if r["model"] == m] for m in models}

    def val(rs, group, metric):
        return [r["summary"].loc[group, metric] for r in rs if group in r["summary"].index]

    # main table
    main_rows = []
    for m, rs in by_model.items():
        row = {"model": m, "seeds": len(rs)}
        for s in SETS + ["Unseen (ColonDB+ETIS+CVC-300)"]:
            row[f"{s} mDice"] = fmt(val(rs, s, "mDice"))
            row[f"{s} mIoU"] = fmt(val(rs, s, "mIoU"))
        row["Params (M)"] = fmt([r["eff"].get("params_M") for r in rs][:1], 2)
        row["GMACs"] = fmt([r["eff"].get("GMACs") for r in rs][:1], 2)
        row["FPS (bs 1)"] = fmt([r["eff"].get("FPS_batch1") for r in rs], 1)
        row["GPU"] = rs[0]["eff"].get("device", "")
        main_rows.append(row)
    main = pd.DataFrame(main_rows)
    main.to_csv(out / "main_table.csv", index=False)

    # full metrics
    full = pd.DataFrame([{"model": m, "group": g, **{k: fmt(val(rs, g, k)) for k in METRICS}}
                         for m, rs in by_model.items() for g in GROUPS])
    full.to_csv(out / "full_metrics.csv", index=False)

    # ablation
    abl_models = [m for m in models if m.startswith("camo_") or m == "hybrid"]
    abl = pd.DataFrame([{"model": m,
                         "Seen mDice": fmt(val(by_model[m], "Seen (Kvasir+ClinicDB)", "mDice")),
                         "Unseen mDice": fmt(val(by_model[m], "Unseen (ColonDB+ETIS+CVC-300)", "mDice")),
                         **{f"{s.split(': ')[1]} mDice": fmt(val(by_model[m], s, "mDice")) for s in SUBSETS},
                         **{f"{s.split(': ')[1]} n": int(by_model[m][0]["summary"].loc[s, "n"])
                            if s in by_model[m][0]["summary"].index else "" for s in SUBSETS}}
                        for m in abl_models])
    abl.to_csv(out / "ablation_table.csv", index=False)

    # paired significance (first seed of each model; same images)
    pairs = [("camo_full", "hybrid"), ("camo_full", "camo_base"), ("camo_mcca", "camo_se"),
             ("camo_mcca", "camo_base"), ("camo_hgf", "camo_base")]
    pairs += [("camo_full", y) for y in models if y.startswith("yolo26")]
    sig = []
    for a, b in pairs:
        if a not in by_model or b not in by_model:
            continue
        A = by_model[a][0]["per_image"].set_index(["dataset", "image"])
        B = by_model[b][0]["per_image"].set_index(["dataset", "image"])
        common = A.index.intersection(B.index)
        for name, sel in [("all", slice(None)), ("unseen", None), ("low_contrast", "low_contrast"),
                          ("highlight", "highlight"), ("small", "small")]:
            idx = common
            if name == "unseen":
                idx = [i for i in common if i[0] in SETS[2:]]
            elif isinstance(sel, str):
                idx = [i for i in common if A.loc[i, sel]]
            if len(idx) < 10:
                continue
            da, db = A.loc[idx, "mDice"].values, B.loc[idx, "mDice"].values
            diff = da - db
            p = wilcoxon(da, db).pvalue if np.any(diff != 0) else 1.0
            sig.append({"A": a, "B": b, "images": name, "n": len(idx),
                        "mDice A": round(da.mean(), 4), "mDice B": round(db.mean(), 4),
                        "difference": round(diff.mean(), 4), "wilcoxon p": f"{p:.2e}"})
    sig = pd.DataFrame(sig)
    sig.to_csv(out / "significance.csv", index=False)

    with open(out / "all_tables.md", "w") as f:
        for title, df in [("Main table", main), ("Ablation", abl), ("Significance", sig),
                          ("Full metrics", full)]:
            f.write(f"## {title}\n\n{df.to_markdown(index=False) if len(df) else '(empty)'}\n\n")
    print((out / "all_tables.md").read_text())


if __name__ == "__main__":
    main()
