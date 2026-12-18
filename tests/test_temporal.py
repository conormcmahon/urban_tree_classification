"""Tests for flexible temporal compositing in planetscope."""

import numpy as np
import pandas as pd
import pytest

from urban_tree_classification import planetscope


def test_period_of_year_bins():
    dates = pd.to_datetime(["2022-01-01", "2022-01-07", "2022-01-08", "2022-12-31", "2024-12-31"])
    assert planetscope.period_of_year(dates, 7).tolist() == [1, 1, 2, 52, 52]  # Leftover days join the last week.
    assert planetscope.period_of_year(dates, "month").tolist() == [1, 1, 1, 12, 12]
    assert planetscope.period_count(7) == 52 and planetscope.period_count(10) == 36 and planetscope.period_count(14) == 26


def test_fill_gaps_circular_interpolates_and_wraps():
    cube = np.full((1, 4, 1), np.nan, dtype="float32")
    cube[0, :, 0] = [1.0, np.nan, 3.0, np.nan]  # Last period wraps to the first.
    filled, share = planetscope.fill_gaps_circular(cube)
    assert filled[0, :, 0].tolist() == pytest.approx([1.0, 2.0, 3.0, 2.0])
    assert share == pytest.approx(0.5)


def test_fill_gaps_leaves_empty_series_empty():
    cube = np.full((1, 3, 1), np.nan, dtype="float32")
    filled, _ = planetscope.fill_gaps_circular(cube)
    assert np.isnan(filled).all()


def test_cube_features_match_monthly_pipeline():
    random = np.random.default_rng(0)
    bands = planetscope.FOUR_BANDS
    index = pd.MultiIndex.from_product([[1, 2], planetscope.MONTHS], names=["treeid", "month"])
    monthly = pd.DataFrame(random.uniform(0.05, 0.5, size=(24, 4)), index=index, columns=bands)
    expected = planetscope.to_wide(planetscope.zscore_by_tree(planetscope.add_normalized_differences(monthly, bands)), "4b_z")
    cube = monthly.to_numpy("float32").reshape(2, 12, 4)
    features, names = planetscope.cube_features(cube, "4b", bands)
    got = pd.DataFrame(features, columns=[n.replace("_p", "_m") for n in names], index=[1, 2])
    pd.testing.assert_frame_equal(got[expected.columns], expected.astype("float32"), check_names=False, rtol=1e-4, atol=1e-5)


def test_period_composites_respect_years():
    index = pd.MultiIndex.from_tuples(
        [(1, pd.Timestamp("2020-01-03")), (1, pd.Timestamp("2025-01-04")), (1, pd.Timestamp("2025-01-20"))],
        names=["treeid", "date"],
    )
    daily = pd.DataFrame({"red": [9.0, 0.2, 0.4]}, index=index)
    composites = planetscope.period_composites(daily, ["red"], 7, 2023, 2025)
    assert composites.loc[(1, 1), "red"] == pytest.approx(0.2)  # 2020 excluded.
    assert composites.loc[(1, 3), "red"] == pytest.approx(0.4)
