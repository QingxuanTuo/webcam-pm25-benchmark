"""Nanjing matched fixed-configuration image ablation for Reviewer 3."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import GroupKFold

from src.config import IMAGE_FEATURES, ERA5_FEATURES, TEMPORAL_FEATURES
from src.models.benchmark import get_benchmark_models
from src.models.reviewer3_milan import paired_date_bootstrap, _metrics


def run_nanjing_image_comparison(development, test, results_dir, model_seed=42,
                                  n_splits=5, repetitions=5000, bootstrap_seed=20261230):
    """Use supplied local-date partitions, fixed GB settings and complete inputs."""
    development = development.sort_values('time_local').reset_index(drop=True).copy()
    test = test.sort_values('time_local').reset_index(drop=True).copy()
    for frame in [development, test]:
        if not frame.time_local.is_unique:
            raise ValueError('Duplicate local timestamps.')
        frame['date_group'] = pd.to_datetime(frame.time_local).dt.normalize()
    if set(development.date_group) & set(test.date_group):
        raise ValueError('Training and test dates overlap.')
    if len(development) != 2133 or len(test) != 554:
        raise ValueError('Expected original manuscript split: 2,133 development and 554 test rows.')
    features = {'With image': list(IMAGE_FEATURES + TEMPORAL_FEATURES + ERA5_FEATURES),
                'Without image': list(TEMPORAL_FEATURES + ERA5_FEATURES)}
    for frame in [development, test]:
        if not np.isfinite(frame[features['With image']].to_numpy(dtype=float)).all():
            raise ValueError('The manuscript analysis requires all 48 finite predictors.')
    model = get_benchmark_models(model_seed)['Gradient Boosting']
    splits = list(GroupKFold(n_splits=n_splits).split(development, groups=development.date_group))
    fold_rows, test_rows = [], []
    predictions = pd.DataFrame({'time': test.time_local, 'Observed': test.PM25})
    for label, columns in features.items():
        for fold, (tr, va) in enumerate(splits, 1):
            fitted = clone(model).fit(development.iloc[tr][columns], development.iloc[tr].PM25)
            predicted = fitted.predict(development.iloc[va][columns])
            fold_rows.append({'Configuration': label, 'Fold': fold, 'Predictors': len(columns),
                              **_metrics(development.iloc[va].PM25, predicted)})
        fitted = clone(model).fit(development[columns], development.PM25)
        predictions[label] = fitted.predict(test[columns])
        test_rows.append({'Configuration': label, 'Predictors': len(columns),
                          **_metrics(predictions.Observed, predictions[label])})
    # Reproduction check against the original fixed-partition result.
    results_dir = Path(results_dir)
    original = pd.read_csv(results_dir / 'notebook4_external_validation.csv')
    original_rmse = original.loc[original.Model.eq('Gradient Boosting'), 'Test RMSE'].iloc[0]
    if not np.isclose(test_rows[0]['RMSE'], original_rmse, rtol=1e-8, atol=1e-8):
        raise ValueError('48-variable refit does not reproduce original GB RMSE. Check versions, row order and configuration.')
    output = results_dir / 'reviewer3_image_ablation'
    output.mkdir(parents=True, exist_ok=True)
    folds = pd.DataFrame(fold_rows)
    metrics = pd.DataFrame(test_rows)
    summaries = []
    for label, group in folds.groupby('Configuration', sort=False):
        row = {'Configuration': label, 'Predictors': int(group.Predictors.iloc[0])}
        for metric in ['MAE', 'RMSE', 'R2', 'Bias', 'MAPE', 'SMAPE', 'NRMSE']:
            row['CV ' + metric] = group[metric].mean()
            row['CV ' + metric + ' SD'] = group[metric].std(ddof=1)
        summaries.append(row)
    summary = pd.DataFrame(summaries)
    ci, draws = paired_date_bootstrap(predictions, 'Without image', 'With image', repetitions, bootstrap_seed)
    ci['Date convention'] = 'Asia/Shanghai local calendar date'
    ci['Positive difference'] = 'Favors including image descriptors'
    per_date = []
    for date, group in predictions.groupby(pd.to_datetime(predictions.time).dt.normalize()):
        error_without = group['Without image'] - group.Observed
        error_with = group['With image'] - group.Observed
        per_date.append({'Date': date, 'Samples': len(group), 'Mean observed': group.Observed.mean(),
                         'MAE gain': error_without.abs().mean() - error_with.abs().mean(),
                         'RMSE gain': np.sqrt((error_without ** 2).mean()) - np.sqrt((error_with ** 2).mean())})
    folds.to_csv(output / 'cv_fold_results.csv', index=False)
    summary.to_csv(output / 'cv_summary.csv', index=False)
    metrics.to_csv(output / 'common_holdout_results.csv', index=False)
    predictions.to_csv(output / 'matched_holdout_predictions.csv', index=False)
    ci.to_csv(output / 'paired_date_bootstrap_summary.csv', index=False)
    draws.to_csv(output / 'paired_date_bootstrap_draws.csv', index=False)
    pd.DataFrame(per_date).to_csv(output / 'per_date_image_gain.csv', index=False)
    pd.DataFrame([
        {'Item': 'Model', 'Value': 'Fixed Gradient Boosting; no retuning or per-split selection'},
        {'Item': 'Model seed', 'Value': model_seed},
        {'Item': 'Bootstrap seed', 'Value': bootstrap_seed},
        {'Item': 'Bootstrap draws', 'Value': repetitions},
        {'Item': 'Date convention', 'Value': 'Asia/Shanghai local dates'},
        {'Item': 'Comparison', 'Value': 'Without image minus with image; positive favors imagery'},
        {'Item': 'Interval', 'Value': '2.5th/97.5th percentiles of whole-date resampling with replacement'},
        {'Item': 'Limitations', 'Value': 'Conditional on fitted models and this split; no training uncertainty or cross-date serial correlation adjustment'},
        {'Item': 'Preprocessing', 'Value': 'Same complete-case rows; no interpolation or imputation'},
    ]).to_csv(output / 'analysis_protocol.csv', index=False)
    return summary, metrics, ci
