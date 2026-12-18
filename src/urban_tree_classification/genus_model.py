"""Genus classifier, spatially grouped cross-validation and scoring.

The model is scikit-learn's histogram gradient boosting with balanced class
weights (the same settings as the LiDAR-only genus exploration in
urban_lidar_processing, so results are comparable). Miller et al. used
XGBoost with an unweighted 80/20 random split; gradient boosting is the
same model family.

Folds are grouped by LiDAR tile (StratifiedGroupKFold), so neighbouring
street trees, which are often the same genus and planted together, are
never split between training and test.
"""

import numpy as np
import pandas as pd
import sklearn.ensemble
import sklearn.metrics
import sklearn.model_selection

FOLD_COUNT = 5
RANDOM_SEED = 0


def make_model(class_weight="balanced"):
    """Gradient boosting classifier; class_weight=None weights every crown equally (as Miller)."""
    return sklearn.ensemble.HistGradientBoostingClassifier(
        max_iter=300, learning_rate=0.1, class_weight=class_weight, random_state=RANDOM_SEED
    )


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
        class_weight: passed to make_model.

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
        model = make_model(class_weight).fit(features[train], genus_codes[train])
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
