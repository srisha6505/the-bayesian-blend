# The Bayesian Blend Dataset (BAH 2026, PS-7)

Cross-survey, real, labelled light-curve dataset for exoplanet transit classification, built
for ISRO Bharatiya Antariksh Hackathon 2026, Problem Statement 7.

## Files
- `bayesian_blend_dataset.parquet` / `.csv`: one row per star, 7,943 stars.

## Provenance and pipeline stage
Light curves pulled from the public NASA archives (Kepler, K2, TESS via MAST / AWS Open Data
`s3://stpubdata`). Labels from the mission dispositions: Kepler KOI (CONFIRMED / FALSE
POSITIVE), TESS TOI and TESS eclipsing-binary catalog, K2 dispositions. Single-quarter (Kepler
~33 d) / single-sector (TESS ~27 d) / single-campaign (K2 ~77 d) baseline per star.

This file is NOT raw photometry. Raw light curves are roughly 1 to 5 MB per star (gigabytes in
total) and are not stored. This dataset is the output of the extraction stage: each folded light
curve is compressed to one ~1 KB row of 28 features plus the recovered parameters. Pipeline:
`raw light curve (external)  ->  detrend + BLS (Stage 1)  ->  28-feature extraction (Stage 2)  ->  this table`.
Regenerate by fetching the light curves and running `feature_bank.py`.

## Contents (7,943 stars)
| label | meaning (PS-7 taxonomy) | n |
| --- | --- | --- |
| planet | transit | 2,087 |
| false_positive | blend / mimic | 2,224 |
| eclipsing_binary | eclipse | 1,594 |
| non_transiting | other | 2,038 |

Surveys: Kepler 4,996 | TESS 2,486 | K2 461.

## Columns
- `survey`, `id` (KIC / TIC / EPIC), `label`.
- 28 flux-only features (transit shape, U-vs-V geometry, odd/even depth, secondary-eclipse
  strength, periodogram and model-comparison diagnostics): `depth_ppm`, `snr`, `oddeven_sig`,
  `sec_sig`, `sec_ratio`, `flatness`, `symmetry`, `depth_consist`, `n_transits`, `durfrac`,
  `log_period`, `sde`, `peak_ratio`, `binned_entropy`, `fft_ratio`, `cid_ce`, `c3`,
  `autocorr_p`, `n_peaks`, `mod_sec_sig`, `mod_ter_sig`, `mod_pos_sig`, `sine_chi2_ratio`,
  `pt_snr_std`, `boxiness`, `shape`, `sec_sigma`, `sec_depth`.
- Stage-1 recovered parameters: `rec_sde`, `rec_period_d`, `rec_depth_frac`, `rec_duration_d`.

## Reproduce
- Detection + characterization: `stage1_detection.ipynb`
- Classification: `stage2_classification.ipynb`

## Headline results
- Detection PR-AUC 0.89, precision 0.94 at 7.1 sigma.
- Classification planet-vs-rest ROC-AUC 0.919, macro 0.934, planet-vs-FP 0.911 (group-aware CV).
- Cross-survey Kepler+K2 -> TESS ROC-AUC 0.855.
- Period recovered within 2% for 93% of confident detections; depth log-correlation 0.81.
- Flux only, 28 features, no neural nets.
