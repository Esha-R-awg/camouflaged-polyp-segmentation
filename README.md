# Camouflaged Polyp Segmentation

Research code for segmenting colorectal polyps in colonoscopy images, treated as a
**camouflaged object** problem: polyps often have colour and texture close to the
surrounding mucosa. The study looks at *which* polyps current models fail on and builds
lightweight CNN + Transformer models aimed at those failures.

> **Status:** work in progress (research internship, NIT Tiruchirappalli). Results below are
> from a single training seed; multi-seed results will be added.

## Approach

- **Backbone:** MobileNetV3-Large (local detail) and Swin-T (global context) used in parallel.
- **Decoder:** slim top-down decoder (64 channels) with a prediction at every stage
  (deep supervision) and the PraNet structure loss.
- **Phase 2 (in progress):** 448 x 448 input and a **Center-Surround Contrast (CSC)** module on
  the decoder's skip features. CSC compares each location with its local surroundings at two
  scales (the local-contrast idea used in infrared small-target detection), so small polyps
  that differ subtly from nearby mucosa are highlighted without relying on the coarse
  prediction. A spatial-attention control with the same layers but no contrast operator
  isolates the effect of the contrast itself.
- **Failure-mode evaluation:** every test image is tagged by rules fixed before training
  (`polyp_benchmark/attributes.py`):
  - *low contrast*: lowest third of polyp-vs-surrounding-mucosa colour difference (CIELAB)
  - *highlight*: specular highlights on or next to the polyp
  - *small*: polyp area below 2% of the image

## Protocol

Standard PraNet split: train on 1,450 images (900 Kvasir-SEG + 550 CVC-ClinicDB), with a
fixed 10% validation split for model selection; test on Kvasir (100), CVC-ClinicDB (62),
and three unseen datasets: CVC-ColonDB (380), ETIS-LaribPolypDB (196), CVC-300 (60).
Input 224 x 224, 50 epochs, AdamW, single NVIDIA T4.

Data: `TrainDataset` and `TestDataset` from the [PraNet repository](https://github.com/DengPingFan/PraNet).
The datasets are not redistributed here; see their original licences.

## Phase 1 results (seed 42)

| Model | Kvasir | ClinicDB | ColonDB | ETIS | CVC-300 | Unseen avg | Params (M) | GMACs |
|---|---|---|---|---|---|---|---|---|
| Original hybrid (concat fusion + U-Net) | 0.902 | 0.877 | 0.717 | 0.719 | 0.872 | 0.732 | 55.5 | 12.3 |
| YOLO26s-seg (352 x 352 input) | 0.889 | 0.909 | 0.711 | 0.596 | **0.879** | 0.692 | 11.4 | 5.7 |
| **camo_base** (slim decoder) | **0.910** | **0.914** | 0.760 | **0.735** | 0.878 | **0.763** | 31.2 | 5.3 |
| camo_se (+ SE attention) | 0.905 | 0.891 | **0.763** | 0.721 | 0.875 | 0.760 | 31.2 | 5.3 |
| camo_mcca (+ contrast attention) | 0.904 | 0.896 | 0.756 | 0.730 | 0.877 | 0.759 | 31.2 | 5.3 |
| camo_hgf (+ highlight gating) | 0.902 | 0.894 | 0.760 | 0.706 | 0.852 | 0.752 | 31.2 | 5.3 |
| camo_full (contrast attention + highlight gating) | 0.906 | 0.899 | 0.757 | 0.726 | 0.871 | 0.758 | 31.2 | 5.3 |

Values are mean Dice per image. Full metrics (mIoU, S-measure, E-measure, weighted F, MAE),
failure-mode subsets and paired Wilcoxon tests are in [`results/phase1/paper_tables`](results/phase1/paper_tables).

**Findings so far**

- The slim decoder halves complete misses (Dice < 0.1) relative to the original hybrid
  (5.8% vs 10.5% of test images) with 44% fewer parameters and 57% fewer MACs.
- Highlight gating lowers accuracy (paired Wilcoxon p = 0.008): images with highlights turned
  out to be the *easier* ones, since highlights often lie on the protruding polyp itself.
- Contrast attention (MCCA) performs on par with standard SE attention and with no attention.
- The main remaining failure is **small polyps** (mDice 0.64 vs 0.85 for the rest), mostly in
  the unseen ETIS and ColonDB sets (198 of 225 small polyps). This is the focus of phase 2.
- The slim decoder's reduction in complete misses relative to the original hybrid is
  significant (exact McNemar test on misses, p = 1.4e-7), while the per-image Dice of images
  both models detect is essentially unchanged.

## Phase 2 and published methods (3 seeds where shown)

| Model | Unseen mDice | Small-polyp mDice | Missed (Dice < 0.1) | GMACs |
|---|---|---|---|---|
| Original hybrid (224) | 0.728 ± 0.011 | 0.579 | 7.1% | 12.3 |
| **camo_base (224)** | **0.767 ± 0.005** | **0.641** | **4.4%** | **5.3** |
| camo_base448 | 0.756 ± 0.011 | 0.613 | 6.8% | 21.1 |
| camo_sa448 (control) | 0.748 ± 0.006 | 0.602 | 7.3% | 21.2 |
| camo_csc448 (center-surround contrast) | 0.745 ± 0.009 | 0.613 | 7.5% | 21.2 |
| PraNet (authors' released maps) | 0.706 | 0.504 | 12.9% | - |

- Higher resolution (448) increases misses on unseen hospitals (McNemar p = 5.5e-4); the
  center-surround contrast module does not beat its spatial-attention control.
- Scored from its released maps, PraNet's per-dataset mDice is within 0.01 of the values in
  its paper, which checks our evaluation; camo_base misses about a third as many polyps.
- Results: [`results/phase2`](results/phase2) and [`results/published_methods`](results/published_methods).

## Repository layout

```
models/              original encoder, fusion and decoder modules
losses/              original Dice + BCE loss
polyp_benchmark/     data checks, models, training, evaluation, YOLO baseline, tables
notebooks/           Kaggle notebook that runs every experiment end to end
results/             phase1, phase2 and published_methods: per-run metrics, histories, splits, tables
```

## Reproducing

The simplest route is Kaggle: import `notebooks/polyp_experiments_kaggle.ipynb` (phase 1) or
`notebooks/phase2_small_polyps_kaggle.ipynb` (phase 2), set Accelerator to GPU T4 x2 and
Internet on, then **Save & Run All**. The notebook downloads the data, trains every model,
and writes `results.zip`.

Locally (CUDA GPU recommended):

```bash
pip install -r requirements.txt
python polyp_benchmark/check_data.py --data-root DATA
python polyp_benchmark/train.py     --data-root DATA --model camo_base --out runs/camo_base_s42
python polyp_benchmark/evaluate.py  --data-root DATA --run runs/camo_base_s42
python polyp_benchmark/aggregate.py --runs runs --out paper_tables
```

## Acknowledgements

Evaluation metrics use [py-sod-metrics](https://github.com/lartpang/PySODMetrics); the data split
and structure loss follow [PraNet](https://github.com/DengPingFan/PraNet); the YOLO baseline uses
[Ultralytics](https://github.com/ultralytics/ultralytics) (AGPL-3.0).

## License

MIT, see [LICENSE](LICENSE).
