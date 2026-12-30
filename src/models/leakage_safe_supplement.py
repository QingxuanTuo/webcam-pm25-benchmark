"""Additional manuscript experiments using partition-specific preprocessing."""
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import GroupKFold
from src.config import ALL_FEATURES, IMAGE_FEATURES, ERA5_FEATURES, ARPA_FEATURES, TEMPORAL_FEATURES, TARGET
from src.models.benchmark import get_benchmark_models
from src.features.evaluation import clean_reference_normalize, evaluate_regression, inverse_frequency_weights


def run_supplement(development, test, temporal_development, temporal_test,
                   preprocess_partition, output_dir, seed=42, n_splits=5):
    """Export full fold metrics, paired ablations, weighting and normalization."""
    output_dir.mkdir(parents=True, exist_ok=True)
    development = development.sort_values('time').reset_index(drop=True)
    test = test.sort_values('time').reset_index(drop=True)
    models = get_benchmark_models(seed)
    splits = list(GroupKFold(n_splits=n_splits).split(development, groups=development['date_group']))

    def fit_predict(train, heldout, features, model, normalize=False, weighted=False):
        train, heldout, _ = preprocess_partition(train.copy(), heldout.copy(), features)
        if normalize:
            reference = train.copy()
            train, _ = clean_reference_normalize(reference, train, IMAGE_FEATURES, TARGET)
            heldout, _ = clean_reference_normalize(reference, heldout, IMAGE_FEATURES, TARGET)
        estimator = clone(model)
        kwargs = {}
        if weighted:
            kwargs['sample_weight'] = inverse_frequency_weights(train['time'].dt.to_period('M'))
        estimator.fit(train[features], train[TARGET], **kwargs)
        prediction = estimator.predict(heldout[features])
        predictions = pd.DataFrame({'time': heldout['time'].to_numpy(), 'Observed': heldout[TARGET].to_numpy(), 'Predicted': prediction})
        return evaluate_regression(heldout[TARGET], prediction), predictions

    fusion_sets = {'Image': IMAGE_FEATURES, 'Image + ERA5': IMAGE_FEATURES + ERA5_FEATURES,
                   'Image + ERA5 + ARPA': IMAGE_FEATURES + ERA5_FEATURES + ARPA_FEATURES,
                   'All sources': ALL_FEATURES}
    records = []
    for name in ['Ridge', 'Random Forest']:
        for configuration, features in fusion_sets.items():
            for fold, (tr, va) in enumerate(splits, 1):
                metrics, _ = fit_predict(development.iloc[tr], development.iloc[va], features, models[name])
                records.append({'Model': name, 'Configuration': configuration, 'Fold': fold, **metrics})
    fusion = pd.DataFrame(records)
    fusion.to_csv(output_dir / 'progressive_fusion_fold_results.csv', index=False)
    fusion.groupby(['Model', 'Configuration']).agg({m: ['mean', 'std'] for m in ['MAE','RMSE','R2','MAPE','SMAPE','NRMSE']}).to_csv(output_dir / 'progressive_fusion_summary.csv')

    records, prediction_frames = [], []
    sets = {'All sources': ALL_FEATURES}
    for source, columns in [('Image', IMAGE_FEATURES), ('ERA5', ERA5_FEATURES), ('ARPA', ARPA_FEATURES), ('Temporal', TEMPORAL_FEATURES)]:
        sets['Without ' + source] = [c for c in ALL_FEATURES if c not in columns]
    for configuration, features in sets.items():
        for fold, (tr, va) in enumerate(splits, 1):
            metrics, _ = fit_predict(development.iloc[tr], development.iloc[va], features, models['Random Forest'])
            records.append({'Configuration': configuration, 'Fold': fold, **metrics})
        metrics, predictions = fit_predict(development, test, features, models['Random Forest'])
        prediction_frames.append(predictions.assign(Configuration=configuration))
    ablation = pd.DataFrame(records)
    baseline = ablation.loc[ablation.Configuration.eq('All sources'), ['Fold', 'RMSE','R2']]
    paired = ablation.merge(baseline, on='Fold', suffixes=('', ' baseline'))
    paired['RMSE change'] = paired['RMSE'] - paired['RMSE baseline']
    paired['R2 change'] = paired['R2'] - paired['R2 baseline']
    paired.to_csv(output_dir / 'complete_ablation_fold_results.csv', index=False)
    paired.groupby('Configuration')[['RMSE change','R2 change']].agg(['mean','std']).to_csv(output_dir / 'complete_ablation_change_summary.csv')
    pd.concat(prediction_frames).to_csv(output_dir / 'complete_ablation_holdout_predictions.csv', index=False)

    records = []
    for label, train, heldout in [('Common hold-out', development, test), ('Strict temporal hold-out', temporal_development, temporal_test)]:
        for weighted in [False, True]:
            metrics, predictions = fit_predict(train, heldout, ALL_FEATURES, models['Gradient Boosting'], weighted=weighted)
            records.append({'Evaluation': label, 'Weighting': 'Equal year-month' if weighted else 'None', **metrics})
    weighting = pd.DataFrame(records)
    weighting.to_csv(output_dir / 'weighting_sensitivity_results.csv', index=False)

    records, predictions = [], []
    for normalize in [False, True]:
        label = 'Clean-reference normalized' if normalize else 'Raw'
        for fold, (tr, va) in enumerate(splits, 1):
            metrics, pred = fit_predict(development.iloc[tr], development.iloc[va], ALL_FEATURES, models['Gradient Boosting'], normalize=normalize)
            records.append({'Representation': label, 'Fold': fold, **metrics})
            predictions.append(pred.assign(Representation=label, Fold=fold))
        metrics, pred = fit_predict(development, test, ALL_FEATURES, models['Gradient Boosting'], normalize=normalize)
        pd.DataFrame([{'Representation': label, **metrics}]).to_csv(output_dir / ('clean_reference_' + ('normalized' if normalize else 'raw') + '_holdout_results.csv'), index=False)
        pred.to_csv(output_dir / ('clean_reference_' + ('normalized' if normalize else 'raw') + '_holdout_predictions.csv'), index=False)
    clean = pd.DataFrame(records)
    clean.to_csv(output_dir / 'clean_reference_fold_results.csv', index=False)
    clean.groupby('Representation').agg({m: ['mean','std'] for m in ['MAE','RMSE','R2','MAPE','SMAPE','NRMSE']}).to_csv(output_dir / 'clean_reference_summary.csv')
    pd.concat(predictions).to_csv(output_dir / 'clean_reference_cv_predictions.csv', index=False)
    return fusion, paired, weighting, clean
