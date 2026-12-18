"""Tests for training_table helpers and genus_model cross-validation."""

import numpy as np
import pandas as pd

from urban_tree_classification import genus_model, training_table


def test_common_genera_covers_share_with_fewest_genera():
    labels = pd.DataFrame({"genus": ["A"] * 60 + ["B"] * 30 + ["C"] * 10})
    assert training_table.common_genera(labels, coverage=0.85) == ["A", "B"]
    assert training_table.common_genera(labels, coverage=0.95) == ["A", "B", "C"]


def test_summer_ndvi_filter_fails_low_or_missing_years():
    table = pd.DataFrame(
        {"summer_ndvi_2021": [0.6, 0.6, 0.6], "summer_ndvi_2022": [0.5, 0.2, np.nan], "other": [1, 2, 3]}
    )
    assert training_table.passes_summer_ndvi(table).tolist() == [True, False, False]


def test_training_filter_and_size_matched_control_train_on_fewer_crowns():
    random = np.random.default_rng(1)
    codes = np.repeat([0, 1], 100)
    features = (codes[:, None] + random.normal(0, 0.3, size=(200, 2))).astype("float32")
    tiles = np.arange(200) // 10
    folds = genus_model.tile_folds(codes, tiles, fold_count=4)
    keep = np.arange(200) % 2 == 0
    for predicted in (
        genus_model.cross_validated_predictions(features, codes, folds),
        genus_model.cross_validated_predictions(features, codes, folds, train_mask=keep),
        genus_model.cross_validated_predictions(features, codes, folds, size_matched_to=keep),
    ):
        assert (predicted >= 0).all()  # Every crown is predicted.
        assert genus_model.scores(codes, predicted)["overall_accuracy"] > 0.9
