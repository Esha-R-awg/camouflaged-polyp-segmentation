# polyp_benchmark

Everything for the camouflage-aware polyp segmentation study: data checks, the proposed
model and its ablations, the YOLO26 baseline, evaluation, and the tables for the paper.
The original files in `models/` and `losses/` are used unchanged.

## Files

| File | What it does |
| --- | --- |
| `../notebooks/` | Kaggle notebooks that run every experiment, then build the paper tables |
| `check_data.py` | Checks layout, pairing, image counts, mask values and train/test leakage |
| `data.py` | PraNet-layout dataset, binarised masks, separate train / eval transforms, saved split |
| `camo_model.py` | Proposed network: highlight-gated fusion + Mucosa-Contrast Channel Attention, deep supervision, structure loss |
| `model_zoo.py` | All models by name (below) |
| `train.py` | Training; best epoch picked on a fixed 10% validation split, never on test data |
| `evaluate.py` | Five test sets, seen / unseen averages, failure-mode subsets, params / GMACs / FPS |
| `attributes.py` | Failure-mode rules: low mucosal contrast, specular highlights, small polyps |
| `yolo_baseline.py` | YOLO26-seg trained and scored under the same split and metrics |
| `aggregate.py` | Main table, ablation table, per-image Wilcoxon tests, all as CSV + Markdown |

## Models

| Name | Fusion | Channel attention | Role |
| --- | --- | --- | --- |
| `hybrid` | concat (original) | none | your existing network |
| `camo_base` | plain | none | new slim decoder, no proposed modules |
| `camo_se` | plain | SE (global pooling) | control: is any attention enough? |
| `camo_mcca` | plain | MCCA | effect of Module 1 |
| `camo_hgf` | highlight-gated | none | effect of Module 2 |
| `camo_full` | highlight-gated | MCCA | phase 1 proposal |
| `camo_base448` | plain, 448 input | none | phase 2 baseline |
| `camo_sa448` | plain, 448 input | spatial attention on skips | control for CSC |
| `camo_csc448` | plain, 448 input | Center-Surround Contrast on skips | phase 2 proposal |

Measured size: `hybrid` 55.5 M params / 12.3 GMACs (224); `camo_*` 31.2 M / 5.3 GMACs (224) and 31.2 M / 21.6–21.8 GMACs (448).

## Changes from the old `train.py`

1. Validation images no longer get training augmentations.
2. Model selection uses a fixed 10% validation split (`splits.json`); test sets are never seen in training.
3. Masks are binarised at 127.
4. Validation runs under `torch.no_grad()`.
5. Metrics are means over images (polyp-paper convention), not pooled over a batch.
6. Every run saves `config.json`, `history.csv`, `splits.json`, `best.pth`, `last.pth`.

## Data

Train on 1,450 images (900 Kvasir + 550 CVC-ClinicDB); test on Kvasir (100), CVC-ClinicDB (62),
CVC-ColonDB (380), ETIS-LaribPolypDB (196), CVC-300 (60). Download `TrainDataset.zip` and
`TestDataset.zip` from the PraNet README: https://github.com/DengPingFan/PraNet

## Outputs

`runs/<model>_s<seed>/`: `summary.csv`, `per_image.csv`, `efficiency.json`, `history.csv`.
`paper_tables/`: `main_table.csv`, `ablation_table.csv`, `significance.csv`, `full_metrics.csv`,
`all_tables.md`, `curves.png`.
