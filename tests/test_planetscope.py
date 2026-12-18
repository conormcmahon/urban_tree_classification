"""Tests for planetscope: per-band filtering, daily aggregation, composites and indices."""

import numpy as np
import pandas as pd
import pytest

from urban_tree_classification import planetscope


def make_scenes(rows):
    """Per-scene table from (treeid, date, {band: (value, accepted)}) tuples; other bands absent."""
    records = []
    for tree_id, date, bands in rows:
        record = {"treeid": tree_id, "date": pd.Timestamp(date)}
        for band in planetscope.EIGHT_BANDS:
            value, accepted = bands.get(band, (np.nan, 0))
            record[planetscope.value_column(band)] = value
            record[planetscope.accepted_column(band)] = accepted
        records.append(record)
    return pd.DataFrame(records)


def test_mask_unaccepted_is_per_band():
    scenes = make_scenes([(1, "2022-07-01", {"red": (0.05, 1), "nir": (0.40, 0)})])
    accepted, present = planetscope.mask_unaccepted(scenes, ["red", "nir"])
    assert accepted.loc[0, "red"] == pytest.approx(0.05)
    assert np.isnan(accepted.loc[0, "nir"])  # Rejected NIR dropped...
    assert present.loc[0, "nir"] == pytest.approx(0.40)  # ...but still counted as present.


def test_daily_mean_averages_scenes_of_a_day():
    scenes = pd.DataFrame(
        {"treeid": [1, 1, 1], "date": pd.to_datetime(["2022-07-01", "2022-07-01", "2022-07-02"]), "red": [0.1, 0.3, 0.5]}
    )
    daily = planetscope.aggregate_daily(scenes, ["red"], "mean")
    assert daily.loc[(1, pd.Timestamp("2022-07-01")), "red"] == pytest.approx(0.2)
    assert len(daily) == 2


def test_daily_max_sun_elevation_picks_best_lit_scene_per_band():
    scenes = pd.DataFrame(
        {
            "treeid": [1, 1],
            "date": pd.to_datetime(["2022-07-01", "2022-07-01"]),
            "sun_elevation": [60.0, 40.0],
            "red": [0.1, 0.3],
            "nir": [np.nan, 0.4],  # Rejected in the best-lit scene.
        }
    )
    daily = planetscope.aggregate_daily(scenes, ["red", "nir"], "max_sun_elevation")
    assert daily.loc[(1, pd.Timestamp("2022-07-01")), "red"] == pytest.approx(0.1)
    assert daily.loc[(1, pd.Timestamp("2022-07-01")), "nir"] == pytest.approx(0.4)


def test_max_sun_elevation_without_sun_elevation_fails_clearly():
    scenes = pd.DataFrame({"treeid": [1], "date": pd.to_datetime(["2022-07-01"]), "red": [0.1]})
    with pytest.raises(ValueError, match="sun_elevation"):
        planetscope.aggregate_daily(scenes, ["red"], "max_sun_elevation")


def test_monthly_composite_averages_days_across_years():
    index = pd.MultiIndex.from_tuples(
        [(1, pd.Timestamp("2021-07-01")), (1, pd.Timestamp("2022-07-15")), (1, pd.Timestamp("2022-08-01"))],
        names=["treeid", "date"],
    )
    daily = pd.DataFrame({"red": [0.1, 0.3, 0.6]}, index=index)
    monthly = planetscope.monthly_composites(daily, ["red"])
    assert monthly.loc[(1, 7), "red"] == pytest.approx(0.2)
    assert monthly.loc[(1, 8), "red"] == pytest.approx(0.6)


def test_normalized_difference_puts_longer_wavelength_first():
    composites = pd.DataFrame({"red": [0.1], "nir": [0.5]})
    with_indices = planetscope.add_normalized_differences(composites, ["red", "nir"])
    assert with_indices.loc[0, "nd_nir_red"] == pytest.approx(0.4 / 0.6)
    assert len(planetscope.normalized_difference_pairs(planetscope.EIGHT_BANDS)) == 28
    assert len(planetscope.normalized_difference_pairs(planetscope.FOUR_BANDS)) == 6


def test_zscore_is_per_tree():
    index = pd.MultiIndex.from_tuples([(1, 1), (1, 2), (2, 1), (2, 2)], names=["treeid", "month"])
    composites = pd.DataFrame({"red": [1.0, 3.0, 10.0, 30.0]}, index=index)
    zscored = planetscope.zscore_by_tree(composites)
    # Each tree has mean 0; sample SD of (1, 3) is sqrt(2).
    assert zscored.loc[(1, 1), "red"] == pytest.approx(-1 / np.sqrt(2))
    assert zscored.loc[(2, 2), "red"] == pytest.approx(1 / np.sqrt(2))


def test_process_trees_builds_features_and_counts():
    rows = []
    for month in planetscope.MONTHS:
        for year in (2021, 2022):
            bands = {band: (0.1 + 0.01 * month, 1) for band in planetscope.EIGHT_BANDS}
            bands["nir"] = (0.5, 1)
            rows.append((7, f"{year}-{month:02d}-10", bands))
    # One extra scene whose red was rejected: present but not accepted.
    rows.append((7, "2022-07-11", {"red": (0.9, 0), "nir": (0.5, 1)}))
    result = planetscope.process_trees(make_scenes(rows), daily_aggregation="mean", ndvi_years=(2021, 2022))
    features = result["features"]
    assert features.loc[7, "4b_red_m07"] == pytest.approx(0.17)  # Rejected 0.9 excluded.
    assert features.loc[7, "8b_nd_nir_red_m01"] == pytest.approx((0.5 - 0.11) / (0.5 + 0.11), rel=1e-5)
    assert not np.isnan(features.loc[7, "4b_z_red_m01"])
    assert features.loc[7, "summer_ndvi_2022"] > 0.3
    counts = result["daily_counts"]
    assert counts.loc[(7, 7), "4b_red_days_present"] == 3
    assert counts.loc[(7, 7), "4b_red_days_accepted"] == 2
