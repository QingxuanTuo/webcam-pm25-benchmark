"""Leakage-safe wrapper for the cached EfficientNet-B0 Fusion reanalysis.

This module keeps date partitions outside preprocessing and fits tabular
preprocessing separately for every development fold and final hold-out fit.
"""
from pathlib import Path
import numpy as np
import pandas as pd

from src.deep_learning import training as cnn_training


def align_embeddings(frame, archive_path, time_column="time"):
    archive = np.load(archive_path, allow_pickle=False)
    keys = pd.to_datetime(archive["time_keys"]).strftime("%Y-%m-%d %H:%M:%S")
    lookup = {key: i for i, key in enumerate(keys)}
    frame_keys = pd.to_datetime(frame[time_column]).dt.strftime("%Y-%m-%d %H:%M:%S")
    positions = [lookup.get(key) for key in frame_keys]
    if any(position is None for position in positions):
        missing = sum(position is None for position in positions)
        raise ValueError(f"Could not align {missing} rows to cached CNN embeddings.")
    return archive["embeddings"][positions].astype(np.float32)


def restrict_to_embedding_keys(frame, archive_path, time_column="time"):
    """Keep only rows represented in a cached embedding archive."""
    archive = np.load(archive_path, allow_pickle=False)
    keys = set(pd.to_datetime(archive["time_keys"]).strftime("%Y-%m-%d %H:%M:%S"))
    frame_keys = pd.to_datetime(frame[time_column]).dt.strftime("%Y-%m-%d %H:%M:%S")
    mask = frame_keys.isin(keys)
    if not mask.any():
        raise ValueError("No dataframe timestamps match this embedding archive. Check that the archive belongs to this split.")
    return frame.loc[mask].sort_values(time_column).reset_index(drop=True), int((~mask).sum())


def run_fusion_with_training_preprocessing(
    development_frame,
    holdout_frame,
    development_embeddings,
    holdout_embeddings,
    tabular_features,
    target,
    preprocess_partition,
    device,
    config,
    random_state=42,
    n_splits=5,
):
    """Run the existing Fusion trainer after fold-specific tabular preprocessing.

    The caller supplies the project preprocessing function. Each outer fold is
    preprocessed from its own training dates before the CNN trainer is called.
    The final hold-out fit is preprocessed from the complete development set.
    """
    development_frame = development_frame.reset_index(drop=True)
    holdout_frame = holdout_frame.reset_index(drop=True)
    outer_splits = cnn_training.build_outer_splits(
        development_frame, n_splits=n_splits, group_column="date_group"
    )
    def preprocess_inner_split(inner_train, inner_validation, outer_validation):
        heldout = np.concatenate([inner_validation, outer_validation])
        train_clean, heldout_clean, _ = preprocess_partition(
            development_frame.iloc[inner_train].copy(),
            development_frame.iloc[heldout].copy(), tabular_features,
        )
        # The notebook preprocessor sorts by time; restore original row order
        # before writing values into the matrix aligned with image embeddings.
        values = np.full((len(development_frame), len(tabular_features)), np.nan, dtype=np.float32)
        for clean in (train_clean, heldout_clean):
            values[clean.index.to_numpy()] = clean[tabular_features].to_numpy(dtype=np.float32)
        if not np.isfinite(values).all():
            raise ValueError("Inner-split preprocessing produced missing or non-finite predictors.")
        return values

    fold_outputs = cnn_training.train_fusion_cross_validation(
        development_frame, development_embeddings,
        np.empty((len(development_frame), len(tabular_features)), dtype=np.float32),
        development_frame[target].to_numpy(dtype=np.float32), outer_splits,
        device=device, config=config, random_state=random_state,
        group_column="date_group", tabular_preprocessor=preprocess_inner_split,
    )
    development_clean, holdout_clean, _ = preprocess_partition(
        development_frame, holdout_frame, tabular_features
    )
    return fold_outputs, development_clean, holdout_clean
