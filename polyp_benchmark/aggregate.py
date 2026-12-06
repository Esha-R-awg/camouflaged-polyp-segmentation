"""
Collect every finished run under --runs into the tables the paper needs.

    python polyp_benchmark/aggregate.py --runs /kaggle/working/runs --out /kaggle/working/paper_tables

Writes:
  main_table.csv        mDice / mIoU per test set + params, GMACs, FPS   (mean +- std over seeds)
  full_metrics.csv      all six metrics per test set per model
  ablation_table.csv    the camo_* variants: seen, unseen, and the three failure-mode subsets
  significance.csv      paired tests on the same test images (each image's Dice first averaged
                        over the seeds a model has): Wilcoxon signed-rank on Dice, and exact
                        McNemar on complete misses (Dice < 0.1)
  all_tables.md         everything above as Markdown, to paste into the chat
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, wilcoxon

ORDER = ["hybrid", "yolo26n-seg", "yolo26s-seg", "yolo26m-seg",
         "camo_base", "camo_se", "camo_mcca", "camo_hgf", "camo_full",
         "camo_base448", "camo_sa448", "camo_csc448",
         "hybrid_struct", "camo_base_nods", "camo_base_dicebce", "camo_base_aug"]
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

    # paired significance: per-image Dice averaged over each model's seeds
    def per_image(m):
        frames = [r["per_image"].set_index(["dataset", "image"]) for r in by_model[m]]
        base = frames[0].copy()
        base["mDice"] = pd.concat([f["mDice"] for f in frames], axis=1).mean(axis=1)
        return base

    pairs = [("camo_base_aug", "camo_base"),            # cross-hospital augmentation
             ("hybrid_struct", "hybrid"),               # loss, old architecture
             ("camo_base_nods", "hybrid_struct"),       # architecture, same loss, no deep supervision
             ("camo_base", "camo_base_nods"),           # deep supervision
             ("camo_base", "camo_base_dicebce"),        # loss, new architecture
             ("camo_csc448", "camo_base448"), ("camo_csc448", "camo_sa448"),
             ("camo_sa448", "camo_base448"), ("camo_base448", "camo_base"),
             ("camo_csc448", "hybrid"), ("camo_base", "hybrid"),
             ("camo_full", "hybrid"), ("camo_full", "camo_base"), ("camo_mcca", "camo_se"),
             ("camo_mcca", "camo_base"), ("camo_hgf", "camo_base")]
    for best in ("camo_csc448", "camo_base"):
        pairs += [(best, y) for y in models if y.startswith("yolo26")]
    pairs += [("camo_base", y) for y in models if y.endswith("(published maps)")]
    sig = []
    for a, b in pairs:
        if a not in by_model or b not in by_model:
            continue
        A, B = per_image(a), per_image(b)
        common = A.index.intersection(B.index)
        for name in ["all", "unseen", "low_contrast", "highlight", "small"]:
            if name == "all":
                idx = list(common)
            elif name == "unseen":
                idx = [i for i in common if i[0] in SETS[2:]]
            else:
                idx = [i for i in common if A.loc[i, name]]
            if len(idx) < 10:
                continue
            da, db = A.loc[idx, "mDice"].values, B.loc[idx, "mDice"].values
            diff = da - db
            p = wilcoxon(da, db).pvalue if np.any(diff != 0) else 1.0
            # exact McNemar test on "missed" (Dice < 0.1): only discordant images count
            ma, mb = da < 0.1, db < 0.1
            n01, n10 = int((~ma & mb).sum()), int((ma & ~mb).sum())
            p_miss = binomtest(n01, n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
            sig.append({"A": a, "B": b, "seeds A": len(by_model[a]), "seeds B": len(by_model[b]),
                        "images": name, "n": len(idx),
                        "mDice A": round(da.mean(), 4), "mDice B": round(db.mean(), 4),
                        "difference": round(diff.mean(), 4),
                        "missed A (<0.1)": round(float((da < 0.1).mean()), 3),
                        "missed B (<0.1)": round(float((db < 0.1).mean()), 3),
                        "wilcoxon p": f"{p:.2e}", "missed McNemar p": f"{p_miss:.2e}"})
    sig = pd.DataFrame(sig)
    sig.to_csv(out / "significance.csv", index=False)

    with open(out / "all_tables.md", "w") as f:
        for title, df in [("Main table", main), ("Ablation", abl), ("Significance", sig),
                          ("Full metrics", full)]:
            f.write(f"## {title}\n\n{df.to_markdown(index=False) if len(df) else '(empty)'}\n\n")
    print((out / "all_tables.md").read_text())


if __name__ == "__main__":
    main()
