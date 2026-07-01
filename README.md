# Project Chhaya छाया

Detection and classification of exoplanet transits in noisy astronomical light curves.
Two-stage pipeline: Box Least Squares detection followed by a gradient-boosted classifier.
Flux only, 28 features, no neural networks, runs on CPU.

**Team:** The Bayesian Blend
**Event:** Bharatiya Antariksh Hackathon 2026, Problem Statement 7
**Live system:** [exo.solar-is.app](https://exo.solar-is.app) runs 24/7, streaming light curves and flagging transit candidates.

| | |
| --- | --- |
| Stars processed | 7,943 (Kepler, TESS, K2) |
| Detection PR-AUC | 0.89 |
| Classification ROC-AUC | 0.919 |
| Cross-survey Kepler to TESS | 0.855 |

---

## The problem

One periodic dip in a star's brightness has four possible causes: a transiting planet, an eclipsing
stellar binary, a diluted blend, or non-transiting variability. The task is to find the periodic dips,
measure their parameters, report significance, and separate real planets from the three impostors, on
noisy data. This maps to five objectives.

| # | Objective | Component |
| --- | --- | --- |
| 1 | Detrend | spline / Savitzky-Golay flattening |
| 2 | Identify periodic dips | Box Least Squares period search |
| 3 | Classify the dip | 28-feature gradient-boosted classifier |
| 4 | Report significance | SDE and SNR vs 7.1 sigma |
| 5 | Characterize the transit | period, depth, duration, validated vs catalog |

---

## Results

### Detection (Stage 1)

| Metric | Value |
| --- | ---: |
| PR-AUC | 0.89 |
| Precision at 7.1 sigma | 0.94 |
| Recall, single quarter | 0.53 |
| Recall, full mission baseline | 0.945 |

### Significance (SDE vs 7.1 sigma)

| Class | Median SDE | Fraction above 7.1 sigma |
| --- | ---: | ---: |
| Binary | 13.7 | 0.87 |
| Planet | 5.8 | 0.39 |
| False positive | 5.8 | 0.39 |
| Other | 4.8 | 0.06 |

Planet and false positive have identical median significance, which is why shape classification is required.

### Parameter recovery (validated vs KOI and TOI, 1,883 planets)

| Parameter | Metric | Value |
| --- | --- | ---: |
| Period | within 2%, confident detections | 0.93 |
| Depth | log-correlation with catalog | 0.81 |
| Duration | within 30% | 0.49 |

### Classification (Stage 2, group-aware 5-fold CV)

| Metric | Value |
| --- | ---: |
| Planet vs rest ROC-AUC | 0.919 |
| Macro 4-class ROC-AUC | 0.934 |
| Planet vs false positive ROC-AUC | 0.911 |
| PR-AUC | 0.845 |
| Macro F1 | 0.770 |

Cross-survey transfer (train on one instrument, test on a disjoint one):

| Train | Test | ROC-AUC | PR-AUC |
| --- | --- | ---: | ---: |
| Kepler + K2 | TESS | 0.855 | 0.672 |
| TESS + K2 | Kepler | 0.777 | 0.655 |

TESS is the evaluation survey, so transfer to TESS is the number that matters.

### Comparison with published methods

| Method | Data | Samples | Baseline | Task | ROC-AUC |
| --- | --- | ---: | --- | --- | ---: |
| Shallue 2018 | Kepler DR24 | 15,737 | ~4 yr | binary | 0.988 |
| Malik 2022 | Kepler DR24 | 15,737 | ~4 yr | binary | 0.948 |
| ExoMiner 2022 | Kepler DR25 | 30,609 | ~4 yr | binary | 1.000 |
| Project Chhaya | Kepler + TESS + K2 | 7,943 | ~33 d | 4-class | 0.919 |

The published classifiers start from pre-detected candidates and use about 4 years of Kepler data. We detect
and classify from raw light curves on about 2.5% of the per-star data, on a harder 4-class task. The 0.037 gap
to the non-network state of the art is the cost of less data, and it closes as baseline is added. ExoMiner's
1.000 is on saturated, imbalanced data; the authors report recall 0.936 at precision 0.99 instead.

References: Shallue and Vanderburg 2018 (AJ 155, 94); Malik, Moster, Obermeier 2022 (MNRAS 513, 5505);
Valizadegan et al. 2022 (ApJ 926, 120).

---

## Repository layout

```
notebooks/
  pitch_demo.ipynb            end-to-end run on one confirmed planet
  stage1_detection.ipynb      detection, significance, characterization (Objectives 1, 4, 5)
  stage2_classification.ipynb classification, confusion, cross-survey (Objectives 2, 3)
stage2_features.py            core light-curve reading and strong features
feature_bank.py              the 28-feature bank
compute_roc.py               cross-validated ROC-AUC, PR-AUC, F1
kepler_push.py               Kepler-only Optuna run
optimize.py                  Optuna hyperparameter search
characterize.py              parameter recovery vs KOI / TOI truth
stage1_score_full.py         detection scoring
gen_dashboard_data.py        builds the web app data payload
data/
  bayesian_blend_dataset.parquet / .csv   7,943 stars, labels, 28 features, recovered params
  DATASET.md                 dataset card
  feature_bank_single.parquet, stage1_bls.parquet
  results/                   saved metric JSONs
  catalogs/                  KOI and TOI reference catalogs
web/                         Project Chhaya frontend (Vite + React + Recharts)
```

---

## Dataset

7,943 real, labelled stars across three surveys, single-quarter or single-sector baseline, 28 flux-only
features. See [data/DATASET.md](data/DATASET.md).

**Download:** the dataset (parquet, csv, README) is published as a
[GitHub Release asset](https://github.com/srisha6505/the-bayesian-blend/releases/latest), not committed to the tree.

| Survey | Planet | False positive | Binary | Other | Total |
| --- | ---: | ---: | ---: | ---: | ---: |
| Kepler | 1,136 | 1,822 | 0 | 2,038 | 4,996 |
| TESS | 656 | 236 | 1,594 | 0 | 2,486 |
| K2 | 295 | 166 | 0 | 0 | 461 |
| Total | 2,087 | 2,224 | 1,594 | 2,038 | 7,943 |

### Data provenance: what stage this data represents

Raw light curves (the photometric time series) are large: roughly 1 to 5 MB per star, and gigabytes across
8,000 stars. **We do not ship raw light curves.** They are fetched on demand from the public NASA archives
(MAST and AWS S3 `stpubdata`, anonymous access, egress paid by STScI). The dataset published here is the
**extracted feature table**, produced after three stages:

```
Stage 0  Acquire      download raw light curve per star          ~1 to 5 MB/star   external, not stored
Stage 1  Preprocess   detrend, then Box Least Squares            period, depth, duration, SDE   (stage1_bls.parquet)
Stage 2  Extract      reduce folded light curve to 28 features   ~1 KB/star        (the shipped dataset)
```

Each roughly 1 MB light curve is compressed to a roughly 1 KB feature row. The shipped dataset is that
**post-extraction, compressed representation**: 7,943 rows, labels, 28 flux features, and the recovered
parameters. That is why it is a few MB rather than gigabytes. To regenerate it from raw data, fetch the light
curves from the archives and run `feature_bank.py` (Stage 2) over them.

---

## Reproduce

```
pip install -r requirements.txt

# classification metrics (ROC-AUC 0.919, macro 0.934, planet-vs-FP 0.911)
python compute_roc.py

# parameter recovery vs catalog truth
python characterize.py
```

Launch Jupyter from the repository root so the notebook data paths resolve. The notebooks ship pre-executed,
so their figures and numbers render without running. Full raw light curves are fetched from the public NASA
archives (MAST and AWS S3 stpubdata); the processed feature table needed for the results above is included.

---

## Web frontend

```
cd web
npm install
npm run dev
```

Light theme, clay-blue accent. Data is fetched from `public/chhaya.json`; swap the URL in `src/data.js` for a
live backend endpoint.

---

## License

MIT. See [LICENSE](LICENSE).
