"""Genus classifier, spatially grouped cross-validation and scoring.

The model is XGBoost (as in Miller et al.) with a fixed number of trees and
balanced class weights. Unlike Miller et al., there is no early stopping:
their script stops on the test set, which makes its scores optimistic.
(Results before 2026-12-18 used scikit-learn's HistGradientBoosting, which
needed too much memory for thousands of features.)

Folds are grouped by square spatial tiles of a chosen size (a grid over
crown centroids; StratifiedGroupKFold), so neighbouring street trees, which
are often the same genus and planted together, are never split between
training and test. The grid is independent of how the LiDAR provider tiled
its data, so the same design carries to other cities.
"""

import os

import numpy as np
import pandas as pd
import sklearn.metrics
import sklearn.model_selection
import sklearn.utils.class_weight
import xgboost

FOLD_COUNT = 5
RANDOM_SEED = 0

# One thread per physical core: hyperthreads slowed XGBoost down in tests.
THREAD_COUNT = max(1, (os.cpu_count() or 2) // 2)

# Side of the square cross-validation tiles. Philadelphia's LiDAR tiles are
# 3,000 US survey feet (914 m); 1 km is the nearest round size.
DEFAULT_TILE_SIZE_M = 1000.0


def fit_model(features, genus_codes, class_weight="balanced", tree_count=300):
    """Fit the XGBoost genus classifier.

    Args:
        features: 2-D float32 array (crowns x features); NaN allowed.
        genus_codes: integer codes; every genus 0..max must be present.
        class_weight: "balanced" gives each genus equal total weight; None
            weights every crown equally (as Miller).
        tree_count: boosting rounds (lower only for quick tests).
    """
    # 64 bins (default 256) and a fifth of the features per tree train up to 3x
    # faster than the defaults, with equal or slightly better accuracy.
    model = xgboost.XGBClassifier(
        n_estimators=tree_count,
        learning_rate=0.1,
        max_depth=6,
        max_bin=64,
        colsample_bytree=0.2,
        tree_method="hist",
        n_jobs=THREAD_COUNT,
        random_state=RANDOM_SEED,
    )
    weights = sklearn.utils.class_weight.compute_sample_weight(class_weight, genus_codes)
    return model.fit(features, genus_codes, sample_weight=weights)


def grid_tiles(x_m, y_m, tile_size_m=DEFAULT_TILE_SIZE_M):
    """Tile label ("column_row") of each point on a square grid anchored at the CRS origin."""
    columns = np.floor(np.asarray(x_m) / tile_size_m).astype(np.int64)
    rows = np.floor(np.asarray(y_m) / tile_size_m).astype(np.int64)
    return np.char.add(np.char.add(columns.astype(str), "_"), rows.astype(str))


def tile_folds(genus_codes, tiles, fold_count=FOLD_COUNT):
    """(train indices, test indices) per fold, grouped by tile and stratified by genus."""
    splitter = sklearn.model_selection.StratifiedGroupKFold(n_splits=fold_count, shuffle=True, random_state=RANDOM_SEED)
    return list(splitter.split(np.zeros(len(genus_codes)), genus_codes, groups=tiles))


def random_folds(genus_codes, fold_count=FOLD_COUNT):
    """(train, test) per fold, stratified by genus but ignoring location (neighbours can split)."""
    splitter = sklearn.model_selection.StratifiedKFold(n_splits=fold_count, shuffle=True, random_state=RANDOM_SEED)
    return list(splitter.split(np.zeros(len(genus_codes)), genus_codes))


def random_holdout(crown_count, test_share=0.2):
    """One unstratified random train/test split, as in Miller et al. (80/20)."""
    order = np.random.default_rng(RANDOM_SEED).permutation(crown_count)
    test_count = round(test_share * crown_count)
    return [(np.sort(order[test_count:]), np.sort(order[:test_count]))]


def cross_validated_predictions(
    features, genus_codes, folds, train_mask=None, size_matched_to=None, class_weight="balanced"
):
    """Out-of-fold predicted genus code for every crown.

    Args:
        features: 2-D array (crowns x features); NaN allowed.
        genus_codes: integer genus code per crown.
        folds: list of (train indices, test indices).
        train_mask: optional boolean array; only crowns where it is True are
            used for training (every test crown is still predicted).
        size_matched_to: optional boolean array; if given, training uses a
            random subset of each fold's training crowns as large as the
            number with size_matched_to True (a control for train_mask that
            removes as many crowns at random).
        class_weight: passed to fit_model.

    Returns:
        Integer array of predicted genus codes; -1 for crowns in no test fold
        (possible with a single holdout split).
    """
    predicted = np.full(len(genus_codes), -1)
    random = np.random.default_rng(RANDOM_SEED)
    for train, test in folds:
        if train_mask is not None:
            train = train[train_mask[train]]
        if size_matched_to is not None:
            train = random.choice(train, size=int(size_matched_to[train].sum()), replace=False)
        model = fit_model(features[train], genus_codes[train], class_weight)
        predicted[test] = model.predict(features[test])
    return predicted


def scores(genus_codes, predicted):
    """Overall accuracy, balanced accuracy (mean recall per genus) and macro F1."""
    return {
        "crowns": len(genus_codes),
        "overall_accuracy": sklearn.metrics.accuracy_score(genus_codes, predicted),
        "balanced_accuracy": sklearn.metrics.balanced_accuracy_score(genus_codes, predicted),
        "macro_f1": sklearn.metrics.f1_score(genus_codes, predicted, average="macro"),
    }


def per_genus_scores(genus_codes, predicted, genera):
    """Recall (producer's accuracy), precision (user's accuracy) and F1 per genus."""
    precision, recall, f1, support = sklearn.metrics.precision_recall_fscore_support(
        genus_codes, predicted, labels=range(len(genera)), average=None, zero_division=0
    )
    return pd.DataFrame({"genus": genera, "crowns": support, "recall": recall, "precision": precision, "f1": f1})
