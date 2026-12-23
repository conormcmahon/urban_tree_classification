"""Tests for temporal_features: feature counts, gap handling and on-disk matrices."""

import numpy as np
import pandas as pd

from urban_tree_classification import planetscope, temporal_features


def write_composite(directory, name, period, tree_ids, rng, empty_share=0.0):
    """A fake composite table with every 4b and 8b band column."""
    count = planetscope.period_count(period)
    columns = {}
    for set_name, bands in temporal_features.SETS.items():
        for band in bands:
            for number in range(1, count + 1):
                values = rng.uniform(0.05, 0.5, len(tree_ids))
                values[rng.random(len(tree_ids)) < empty_share] = np.nan
                columns[planetscope.band_column(set_name, band, number)] = values
    pd.DataFrame(columns, index=pd.Index(tree_ids, name="treeid")).to_parquet(directory / f"composites_{name}_{period}.parquet")


def test_per_year_matrix_counts_names_and_gaps(tmp_path):
    rng = np.random.default_rng(0)
    tree_ids = np.arange(20)
    for year in (2020, 2021):
        write_composite(tmp_path, f"{year}-{year}", "month", tree_ids, rng, empty_share=0.1)
    lidar = rng.random((20, 3)).astype("float32")

    filled = temporal_features.Block("per-year", "month", 2020, 2021)
    # 2020 has 4b only (before 2021); 2021 has 4b and 8b.
    assert temporal_features.feature_count(filled) == 12 * (10 + 10 + 36)
    matrix, names = temporal_features.write_feature_matrix(tmp_path / "m.npy", [filled], tmp_path, tree_ids, lidar, ["a", "b", "c"])
    assert matrix.shape == (20, 3 + 12 * 56) and len(names) == matrix.shape[1]
    assert names[3].startswith("4b_2020_z_") and not any(n.startswith("8b_2020") for n in names)
    np.testing.assert_array_equal(matrix[:, :3], lidar)
    expected, _ = temporal_features.composite_features(tmp_path / "composites_2021-2021_month.parquet", tree_ids, "month", ("4b", "8b"), "_2021")
    np.testing.assert_allclose(matrix[:, 3 + 120 :], expected)
    assert not np.isnan(matrix).any()  # Gaps were filled.

    kept = temporal_features.Block("per-year", "month", 2020, 2021, fill_gaps=False)
    unfilled, _ = temporal_features.write_feature_matrix(tmp_path / "u.npy", [kept], tmp_path, tree_ids)
    assert np.isnan(unfilled).any()


def test_pooled_block_reads_window_composite(tmp_path):
    rng = np.random.default_rng(1)
    tree_ids = np.arange(5)
    write_composite(tmp_path, "2018-2025", 14, tree_ids, rng)
    block = temporal_features.Block("pooled", 14, 2018, 2025)
    matrix, names = temporal_features.write_feature_matrix(tmp_path / "p.npy", [block], tmp_path, tree_ids)
    assert matrix.shape == (5, 26 * 46) and names[0] == "4b_z_blue_p01"
