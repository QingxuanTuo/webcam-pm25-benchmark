# Revised Milan analyses: reproduction and output guide

This directory contains the Milan reanalysis with preprocessing fitted separately
within training partitions. The entry point is
[`notebooks/06_leakage_safe_preprocessing_and_reanalysis.ipynb`](../../notebooks/06_leakage_safe_preprocessing_and_reanalysis.ipynb).
The directory name identifies this preprocessing correction; it does not imply
that model-selection optimism, temporal dependence or transferability limitations
have been eliminated.

## Inputs

Paths below are relative to the repository root.

| Input | Use |
| --- | --- |
| `data/interim/merged_dataset.csv` | Unfilled predictors and PM2.5 targets for the revised analysis |
| `data/processed/final_dataset.csv` | Original retained timestamps only; filled predictors are not reused |
| `src/config.py` | Definitions of the target and all 55 predictors: 18 image, 18 ERA5, 7 ARPA and 12 temporal |
| `src/models/benchmark.py` | Fixed conventional-model configurations |
| `results/model_benchmark/clean_reference_results.csv` | Original common-test score used by the comparison cell in Section 9 |
| `results/deep_learning/development_efficientnet_b0_embeddings.npz` | Timestamp-keyed development-image embeddings for CNN training |
| `results/deep_learning/holdout_efficientnet_b0_embeddings.npz` | Timestamp-keyed common-test image embeddings for CNN training |

The `.npz` embedding caches and `.pt` model artifacts are intentionally excluded
from Git. Notebook 06 reads the caches; it does not download images or create
missing caches automatically. To regenerate them, obtain the images through the
[root data-availability instructions](../../README.md#data-availability), then
run Notebook 05's image-linking, split construction and EfficientNet-B0 embedding
extraction cells, including the common-holdout extraction cell. Use split seed
24 and the ROI in `config/roi.json`. Ensure that the `image_path` values in
`data/interim/image_features.csv` resolve to the downloaded images on your machine.
Notebook 05 may also require its conventional-benchmark CSV during setup; this
is documented in the root README.

Each reference cache contains an `embeddings` array of width 1,280 and timestamp
keys. Development and common-test counts must be 2,905 and 720, with full timestamp
coverage. The reference CNN run excludes zero rows for missing embeddings.
Do not interpret a reduced image-matched sample as reproduction of these scores.

## Execution order

Install the dependencies in the root `requirements.txt`, select the corresponding
Jupyter kernel and open Notebook 06 from the repository root or `notebooks/`.
Run cells in their displayed order for the complete reanalysis.

| Notebook section | Work performed | Additional dependency |
| --- | --- | --- |
| 1–4 | Read unfilled data, recover retained timestamps, generate temporal features, construct dates and define partition-specific preprocessing | Supplied input CSVs |
| 5–7 | Conventional five-fold CV, common test, later-period test and image-source ablation | Sections 1–4 |
| 8 | Frozen EfficientNet-B0 Fusion CV and common test | Both embedding caches |
| 8.1 | Image Only CV/common test and environment export | Section 8 setup and both caches |
| 8.2 | Progressive fusion, all-source removals, year–month weighting and clean-reference normalisation | Sections 1–4; no CNN training required |
| 8.3 | Matched Milan image comparisons, training/test mean baselines and date-bootstrap uncertainty | Saved conventional and Fusion predictions; the development/test frames from earlier cells |
| 8.4 | Revised Figure 5, plotted data, concentration summaries and suggested caption | Saved conventional predictions and development frame; no model refit |
| 9–10 | Original/revised comparison and preprocessing audit | Earlier conventional results and original reference CSV |

For a conventional-only rerun, execute Sections 1–7, 8.2 and 9–10. Section 8.4
can then regenerate Figure 5. Reviewing the saved CSVs does not require images,
caches or model training.

Section 8.3 reuses the saved Fusion predictions for the GB/Fusion comparison.
The reference Fusion prediction CSV has no timestamp column; the implementation
validates its observed values and the common-test cache order before attaching
timestamps. Consequently, this section also needs
`holdout_efficientnet_b0_embeddings.npz` when that legacy CSV is used, even if
Fusion itself is not retrained. The matched conventional-image comparisons and
all bootstrap results from the completed run are supplied as CSVs below.

## Partitions, preprocessing and seeds

The retained dataset contains **3,625 observations from 209 UTC calendar dates**.
The common partition contains 2,905 development observations from 167 dates and
720 test observations from 42 dates. The later-period partition uses 2,826
training observations from the first 167 dates and 799 test observations from
the final 42 dates. Common-test dates span 30 January 2025–7 August 2026;
later-period test dates span 30 June–12 August 2026. Both sets contain 42 dates,
but their distinct date selections have unequal valid hourly coverage.

- **Common split:** sort records chronologically, group UTC dates by year–month,
  and initialise one `numpy.random.default_rng(24)`. Shuffle encountered unique
  dates sequentially across chronological month groups. For a group of `n` dates,
  assign the first `min(max(1, round(0.2 * n)), n - 1)` shuffled dates to testing,
  using Python's rounding rule (ties to even). Each represented month must have
  at least two dates. All observations from a date stay together.
- **Later-period split:** sort all 209 dates and assign the first
  `floor(0.8 * 209) = 167` to training and the last 42 to testing. No random seed
  is needed. The implementation is `src.features.evaluation.temporal_split`.
- **CV:** five-fold `GroupKFold`, grouped by UTC date within development data.
  These folds are not forward-chaining temporal validation.
- **Training preprocessing:** compute medians from unfilled training predictors.
  On sorted training records, linearly interpolate temperature and wind speed
  with `limit=2, limit_area='inside'`; interpolate wind direction through sine
  and cosine components, then reconstruct the angle. Fill remaining gaps using
  training-derived medians/components.
- **Held-out preprocessing:** use training medians for missing raw predictors,
  then generate wind encodings. Held-out values do not supply medians or
  interpolation endpoints; held-out rows are not interpolated together.
- **Gap interpretation:** interpolation may span calendar gaps after held-out
  dates are removed. The two-entry limit counts records, not hours, and does not
  limit the complete missing run to two records. A training endpoint may be later
  than the filled training observation. This is retrospective training
  interpolation, not a fully causal interpolation procedure.
- **Scaling:** Ridge/MLP scaling is fitted inside the training pipeline. CNN
  Fusion applies the inner date split before fitting preprocessing and scaling;
  inner training statistics are applied to inner and outer validation data.
- **Seeds/configurations:** model seed 42; CNN fold seeds 43–47 and refit seed 42.
  Previously selected hyperparameters are retained, without a new search using
  the revised test outcomes. Final CNN durations are the rounded median best
  development-CV epochs: 21 for Fusion and 9 for Image Only in the reference run.

## Output map

| Files | Contents |
| --- | --- |
| `common_holdout_cv_fold_results.csv`, `common_holdout_results.csv` | Conventional CV and common-test metrics |
| `common_holdout_predictions.csv`, `later_period_predictions.csv` | Timestamped conventional-model predictions |
| `later_period_results.csv` | Fixed-configuration later-period conventional-model metrics |
| `cnn_fusion_cv_fold_results.csv`, `cnn_fusion_common_holdout_results.csv` | Revised Fusion CV and test metrics; final refit epoch count |
| `cnn_image_only_cv_fold_results.csv`, `cnn_image_only_common_holdout_results.csv` | Image Only CV and test metrics; final refit epoch count |
| `cnn_fusion_common_holdout_predictions.csv`, `cnn_image_only_common_holdout_predictions.csv` | Saved CNN observed/predicted values |
| `progressive_fusion_fold_results.csv`, `progressive_fusion_summary.csv` | Ridge/Random Forest predictor-source combinations |
| `complete_ablation_fold_results.csv`, `complete_ablation_change_summary.csv` | Random Forest source-removal metrics and paired fold changes |
| `weighting_sensitivity_results.csv` | Equal year–month training weights versus unweighted training; unweighted test metrics |
| `clean_reference_fold_results.csv`, `clean_reference_summary.csv`, `clean_reference_*_holdout_results.csv` | Training-derived clean-reference normalisation comparison |
| `split_summary.csv`, `preprocessing_audit.csv`, `original_vs_leakage_safe_comparison.csv` | Partition ranges, preprocessing settings and selected original/revised scores |
| `reanalysis_environment.csv` | Software versions and device recorded in the actual revised Milan run |
| `reviewer3_milan/matched_metrics_and_baselines.csv` | Matched 55/37-predictor GB results and constant training/test-mean baselines |
| `reviewer3_milan/target_distributions.csv` | Training/test concentration distributions and coverage |
| `reviewer3_milan/paired_date_bootstrap_summary.csv` | Image-associated error gains and Fusion-minus-GB differences with intervals |
| `reviewer3_milan/*_matched_predictions.csv`, `reviewer3_milan/*_per_date_image_gain.csv` | Paired predictions and variation in image-associated gains across test dates |
| `reviewer3_milan/analysis_protocol.csv` | Bootstrap seeds, resampling unit, sign conventions and limitations |
| `figures/figure_5_leakage_safe.pdf`, `figures/figure_5_leakage_safe.png` | Revised manuscript Figure 5 |
| `figures/figure_5_plot_data.csv`, `figures/figure_5_concentration_summary.csv`, `figures/figure_5_metrics.csv` | Exact plotted data, concentration groups and figure metrics |

MAE and RMSE are in µg/m³; R² is dimensionless. MAPE, SMAPE and mean-normalised
NRMSE are percentages. Definitions and zero-target handling are implemented in
`src.features.evaluation.evaluate_regression`. CV SDs describe variation across
the five folds and are not confidence intervals.

## Reference results and interpretation

| Evaluation/configuration | RMSE (µg/m³) | R² |
| --- | ---: | ---: |
| Common test, Gradient Boosting | 5.471 | 0.742 |
| Common test, frozen EfficientNet-B0 Fusion | 5.828 | 0.708 |
| Common test, frozen EfficientNet-B0 Image Only | 6.190 | 0.670 |
| Later-period refit, Gradient Boosting | 5.364 | 0.057 |
| Later-period refit, Random Forest | 5.102 | 0.147 |

The common test assesses withheld dates sampled across the observed period; it
does not establish deployment performance on subsequent dates. The later-period
experiment refits on earlier dates but retains historical hyperparameters rather
than reselecting them using earlier-only data. It is a fixed-configuration refit
sensitivity analysis, not fully prospective model-selection validation.

Matched fixed-configuration Gradient Boosting comparisons reduce RMSE by 0.974
µg/m³ on the common test and 1.113 µg/m³ on the later-period test when images are
included. The 95% whole-date bootstrap intervals are [0.283, 1.648] and
[0.646, 1.611]. Fusion-minus-GB RMSE is 0.357 µg/m³ with interval
[-0.133, 0.832], which does not establish a reliable performance advantage.

These comparisons use 5,000 paired whole-date bootstrap draws, seed 20261229.
Every draw retains all hourly rows of each sampled date, including repeated
copies; MAE/RMSE are pooled over those rows rather than averaged daily RMSEs.
Intervals are percentile intervals conditional on the fitted models and selected
test partition. They exclude training/model-selection uncertainty and do not
adjust for serial dependence between dates. Image gains represent predictive
association in this setting, not a PM2.5-specific optical signal.

The recorded environment is Python 3.12.2 on CPU, NumPy 1.26.4, pandas 2.2.2,
scikit-learn 1.5.1, torch 2.13.0, torchvision 0.28.0, SciPy 1.13.1 and Pillow
10.4.0. The root requirements file is an unpinned dependency list; installation
does not automatically recreate these exact versions. Numerical agreement,
especially for CNN training and stopping epochs, can vary with environment and
device.
