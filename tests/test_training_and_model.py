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


def test_grid_tiles_square_cells_including_negative_coordinates():
    from urban_tree_classification import genus_model

    tiles = genus_model.grid_tiles([0.0, 999.0, 1000.0, -1.0, 2500.0], [0.0, 999.0, 0.0, 0.0, 3100.0], tile_size_m=1000.0)
    assert list(tiles) == ["0_0", "0_0", "1_0", "-1_0", "2_3"]


def test_crs_meters_per_unit():
    import pytest

    from urban_tree_classification import training_table

    assert abs(training_table.crs_meters_per_unit("EPSG:2272") - 0.3048006096) < 1e-9  # US survey feet
    assert training_table.crs_meters_per_unit("EPSG:32618") == 1.0  # UTM, meters
    with pytest.raises(ValueError):
        training_table.crs_meters_per_unit("EPSG:4326")  # Geographic degrees.
