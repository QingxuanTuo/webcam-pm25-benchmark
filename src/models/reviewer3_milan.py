"""Matched Milan comparisons and conditional date-cluster bootstrap summaries."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone

from src.config import ALL_FEATURES, IMAGE_FEATURES, TARGET
from src.features.evaluation import evaluate_regression
from src.models.benchmark import get_benchmark_models


def _metrics(observed, predicted):
    return {**evaluate_regression(observed, predicted),
            'Bias': float(np.mean(np.asarray(predicted) - np.asarray(observed)))}


def paired_date_bootstrap(frame, first, second, repetitions=5000, seed=20261229):
    """Return first-minus-second errors; sample whole dates with replacement.

    RMSE/MAE remain observation-weighted within each resampled collection of
    dates. Models are not refitted; intervals condition on fitted models and
    assume dates are exchangeable. Serial dependence across dates is not modelled.
    """
    frame = frame.copy()
    frame['Date'] = pd.to_datetime(frame['time']).dt.normalize()
    frame['N'] = 1
    for name in [first, second]:
        error = frame[name] - frame['Observed']
        frame[name + '_AE'] = error.abs()
        frame[name + '_SE'] = error ** 2
    columns = ['N', first + '_AE', second + '_AE', first + '_SE', second + '_SE']
    totals = frame.groupby('Date')[columns].sum().to_numpy()
    if len(totals) < 2:
        raise ValueError('At least two dates are required for date resampling.')
    rng = np.random.default_rng(seed)
    draws = totals[rng.integers(0, len(totals), size=(repetitions, len(totals)))].sum(axis=1)
    delta_mae = (draws[:, 1] - draws[:, 2]) / draws[:, 0]
    delta_rmse = np.sqrt(draws[:, 3] / draws[:, 0]) - np.sqrt(draws[:, 4] / draws[:, 0])
    pooled = totals.sum(axis=0)
    observed_deltas = [
        (pooled[1] - pooled[2]) / pooled[0],
        np.sqrt(pooled[3] / pooled[0]) - np.sqrt(pooled[4] / pooled[0]),
    ]
    rows = []
    for metric, delta, value in zip(['MAE', 'RMSE'], [delta_mae, delta_rmse], observed_deltas):
        lo, hi = np.quantile(delta, [0.025, 0.975])
        rows.append({'Metric': metric, 'First': first, 'Second': second,
                     'Difference first minus second': value,
                     'Bootstrap 2.5%': lo, 'Bootstrap 97.5%': hi,
                     'Bootstrap draws': repetitions, 'Bootstrap seed': seed,
                     'Dates': len(totals), 'Observations': len(frame)})
    return pd.DataFrame(rows), pd.DataFrame({'Draw': np.arange(1, repetitions + 1),
                                            'MAE difference': delta_mae, 'RMSE difference': delta_rmse})


def run_milan_analysis(development, common_test, earlier_training, later_test,
                       preprocess_partition, results_dir, project_root,
                       model_seed=42, repetitions=5000, bootstrap_seed=20261229):
    """Fit locked 55/37-variable GB pairs; reuse existing Fusion predictions."""
    results_dir, project_root = Path(results_dir), Path(project_root)
    output = results_dir / 'reviewer3_milan'
    output.mkdir(parents=True, exist_ok=True)
    features = {'With image': list(ALL_FEATURES),
                'Without image': [c for c in ALL_FEATURES if c not in IMAGE_FEATURES]}
    assert len(features['With image']) == 55 and len(features['Without image']) == 37
    model = get_benchmark_models(model_seed)['Gradient Boosting']
    summaries, distributions, comparisons = [], [], []
    common_predictions = None
    for evaluation, train, test, old_file in [
        ('Common hold-out', development, common_test, 'common_holdout_predictions.csv'),
        ('Later-period hold-out', earlier_training, later_test, 'later_period_predictions.csv'),
    ]:
        train = train.sort_values('time').reset_index(drop=True)
        test = test.sort_values('time').reset_index(drop=True)
        if set(pd.to_datetime(train.time).dt.normalize()) & set(pd.to_datetime(test.time).dt.normalize()):
            raise ValueError('Training and test dates overlap.')
        pred = pd.DataFrame({'time': test.time, 'Observed': test[TARGET]})
        for label, columns in features.items():
            tr, te, _ = preprocess_partition(train.copy(), test.copy(), columns)
            fitted = clone(model).fit(tr[columns], tr[TARGET])
            pred[label] = fitted.predict(te[columns])
        # A training-mean climatology is deployable; test-mean is retrospective.
        pred['Training-mean baseline'] = train[TARGET].mean()
        pred['Test-mean baseline (retrospective)'] = test[TARGET].mean()
        for label in list(features) + ['Training-mean baseline', 'Test-mean baseline (retrospective)']:
            summaries.append({'Evaluation': evaluation, 'Configuration': label,
                              'Predictors': len(features[label]) if label in features else 0,
                              **_metrics(pred.Observed, pred[label])})
        for name, subset in [('Training', train), ('Test', test)]:
            distributions.append({'Evaluation': evaluation, 'Partition': name,
                                  'Samples': len(subset), 'Dates': pd.to_datetime(subset.time).dt.normalize().nunique(),
                                  'Start': subset.time.min(), 'End': subset.time.max(),
                                  'Mean': subset[TARGET].mean(), 'SD': subset[TARGET].std(),
                                  'Min': subset[TARGET].min(), 'Median': subset[TARGET].median(),
                                  'Max': subset[TARGET].max()})
        previous = pd.read_csv(results_dir / old_file, parse_dates=['time'])
        previous = previous.loc[previous.Model.eq('Gradient Boosting'), ['time', 'PM25', 'Predicted']]
        check = pred.merge(previous, on='time', validate='one_to_one')
        if len(check) != len(pred) or not np.allclose(check['With image'], check.Predicted, atol=1e-8):
            raise ValueError('Matched full-model refit differs from existing GB predictions; resolve before interpreting comparisons.')
        stem = 'common' if evaluation == 'Common hold-out' else 'later'
        pred.to_csv(output / f'{stem}_matched_predictions.csv', index=False)
        ci, draws = paired_date_bootstrap(pred, 'Without image', 'With image', repetitions, bootstrap_seed)
        ci.insert(0, 'Evaluation', evaluation)
        ci['Comparison'] = 'Image gain: without minus with (positive favors imagery)'
        comparisons.append(ci)
        draws.to_csv(output / f'{stem}_image_gain_bootstrap_draws.csv', index=False)
        # Date-level errors make concentration of gains on a few dates visible.
        date_rows = []
        for date, group in pred.groupby(pd.to_datetime(pred.time).dt.normalize()):
            m1, m2 = _metrics(group.Observed, group['Without image']), _metrics(group.Observed, group['With image'])
            date_rows.append({'Date': date, 'Samples': len(group), 'Mean observed': group.Observed.mean(),
                              'MAE gain': m1['MAE'] - m2['MAE'], 'RMSE gain': m1['RMSE'] - m2['RMSE']})
        pd.DataFrame(date_rows).to_csv(output / f'{stem}_per_date_image_gain.csv', index=False)
        if stem == 'common':
            common_predictions = pred

    fusion = pd.read_csv(results_dir / 'cnn_fusion_common_holdout_predictions.csv')
    if 'time' not in fusion:
        # Legacy export lacked timestamps. Verify its explicit embedding-cache
        # time order and observed vector before attaching timestamps.
        with np.load(project_root / 'results/deep_learning/holdout_efficientnet_b0_embeddings.npz', allow_pickle=False) as archive:
            keys = pd.to_datetime(archive['time_keys'])
        if len(keys) != len(fusion) or not pd.Index(keys).equals(pd.DatetimeIndex(common_predictions.time)):
            raise ValueError('Fusion embedding-cache order does not match common test timestamps.')
        if not np.allclose(fusion.Observed, common_predictions.Observed, rtol=1e-6, atol=1e-5):
            raise ValueError('Fusion observed vector does not match the common test.')
        fusion['time'] = keys
    fusion['time'] = pd.to_datetime(fusion['time'])
    paired = common_predictions[['time', 'Observed', 'With image']].merge(
        fusion[['time', 'Observed', 'Predicted']], on='time', validate='one_to_one', suffixes=('', '_Fusion'))
    if len(paired) != len(common_predictions) or not np.allclose(paired.Observed, paired.Observed_Fusion, rtol=1e-6, atol=1e-5):
        raise ValueError('GB and Fusion targets or timestamps do not match.')
    paired = paired.rename(columns={'With image': 'Gradient Boosting', 'Predicted': 'Fusion'})
    ci, draws = paired_date_bootstrap(paired, 'Fusion', 'Gradient Boosting', repetitions, bootstrap_seed)
    ci.insert(0, 'Evaluation', 'Common hold-out')
    ci['Comparison'] = 'Fusion minus GB (positive favors GB)'
    comparisons.append(ci)
    draws.to_csv(output / 'fusion_vs_gb_bootstrap_draws.csv', index=False)
    paired.to_csv(output / 'fusion_vs_gb_paired_predictions.csv', index=False)
    metrics = pd.DataFrame(summaries)
    distribution = pd.DataFrame(distributions)
    uncertainty = pd.concat(comparisons, ignore_index=True)
    metrics.to_csv(output / 'matched_metrics_and_baselines.csv', index=False)
    distribution.to_csv(output / 'target_distributions.csv', index=False)
    uncertainty.to_csv(output / 'paired_date_bootstrap_summary.csv', index=False)
    protocol = {'Model seed': model_seed, 'Bootstrap seed': bootstrap_seed, 'Bootstrap draws': repetitions,
                'Image gain sign': 'without minus with', 'Model comparison sign': 'Fusion minus GB',
                'Resampling unit': 'UTC calendar date, sampled with replacement; all its rows retained',
                'Metric weighting': 'hourly observations within each sampled date collection',
                'Interval': 'percentile 2.5 and 97.5; conditional on fixed fitted models',
                'Limitations': 'No training/split-selection uncertainty; no cross-date serial-dependence adjustment.',
                'Tuning': 'No additional tuning; both configurations reuse fixed GB hyperparameters.',
                'Later period': 'Earlier data used for refitting; historical hyperparameters not reselected on earlier-only dates.'}
    pd.DataFrame(protocol.items(), columns=['Item', 'Value']).to_csv(output / 'analysis_protocol.csv', index=False)
    return metrics, distribution, uncertainty
