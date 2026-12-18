"""PlanetScope per-tree time series to classification features.

Turns per-scene reflectance samples for individual trees into the seasonal
features of Miller et al. (2026):

1. Drop each band's value where its normalization was not accepted (a
   per-band filter: other bands of the same scene are kept).
2. Aggregate scenes to one value per tree, day and band
   (DAILY_AGGREGATION_METHODS).
3. Average the daily values by calendar month across all years of a window,
   giving 12 monthly composites per band.
4. Add every normalized difference between band pairs (longer wavelength
   first), computed from the monthly composites.
5. Z-score every band and index across the 12 months of each tree.

Two composite sets are built, as in Miller: "4b" uses blue, green, red and
NIR from all scenes over 2018-2025, and "8b" uses all eight SuperDove bands
from 8-band scenes only over 2021-2025 (8-band data begins in mid-2020).
Summer (June-August) NDVI per year is also computed, for the live-tree
filter.

Input: the per-scene sample table (one row per tree and scene) with columns
date, treeid, <band>_reflectance_norm and <band>_norm_accepted.
Outputs: per-tree feature tables and data-loss counts (see process_trees).
"""

import dataclasses
import warnings

import numpy as np
import pandas as pd

# Bands in wavelength order (SuperDove: 443, 490, 531, 565, 610, 665, 705,
# 865 nm). The order sets the direction of each normalized difference.
EIGHT_BANDS = ["coastal_blue", "blue", "green_i", "green", "yellow", "red", "rededge", "nir"]
FOUR_BANDS = ["blue", "green", "red", "nir"]

# A scene is an 8-band (SuperDove) scene if it has a coastal blue value.
EIGHT_BAND_MARKER = "coastal_blue"

MONTHS = list(range(1, 13))
SUMMER_MONTHS = (6, 7, 8)

# How scenes of the same tree and day are combined into one daily value.
#   max_sun_elevation: the scene with the highest sun elevation (among those
#     with an accepted value for that band). Needs a sun_elevation column.
#   mean: the mean of all accepted scene values.
DAILY_AGGREGATION_METHODS = ("max_sun_elevation", "mean")
DEFAULT_DAILY_AGGREGATION = "max_sun_elevation"
SUN_ELEVATION_COLUMN = "sun_elevation"


@dataclasses.dataclass(frozen=True)
class CompositeSet:
    """One set of monthly composites: its bands, years and scene type."""

    name: str
    bands: tuple
    first_year: int
    last_year: int
    eight_band_scenes_only: bool


DEFAULT_COMPOSITE_SETS = (
    CompositeSet("4b", tuple(FOUR_BANDS), 2018, 2025, eight_band_scenes_only=False),
    CompositeSet("8b", tuple(EIGHT_BANDS), 2021, 2025, eight_band_scenes_only=True),
)
# Years checked by the summer NDVI filter (the 4b window).
DEFAULT_NDVI_YEARS = (2018, 2025)


def value_column(band):
    return f"{band}_reflectance_norm"


def accepted_column(band):
    return f"{band}_norm_accepted"


def source_columns(include_sun_elevation=False):
    """Columns to read from the per-scene sample table."""
    columns = ["date", "treeid"]
    for band in EIGHT_BANDS:
        columns += [value_column(band), accepted_column(band)]
    if include_sun_elevation:
        columns.append(SUN_ELEVATION_COLUMN)
    return columns


def normalized_difference_name(band_a, band_b):
    """Index name, longer wavelength first (as in Miller's nd_<b2>_<b1>)."""
    return f"nd_{band_b}_{band_a}"


def normalized_difference_pairs(bands):
    """All (shorter, longer) band pairs of bands, which are in wavelength order."""
    return [(bands[i], bands[j]) for i in range(len(bands)) for j in range(i + 1, len(bands))]


def mask_unaccepted(scenes, bands):
    """Per-scene band values with rejected values set to NaN.

    Args:
        scenes: per-scene rows with date, treeid, and value and accepted
            columns for each band.
        bands: band names to keep.

    Returns:
        (accepted, present): two DataFrames with date, treeid (and
        sun_elevation if present) and one column per band. In accepted a
        value is NaN unless it exists and its normalization was accepted; in
        present it is NaN only where the scene has no value.
    """
    keep = ["date", "treeid"] + ([SUN_ELEVATION_COLUMN] if SUN_ELEVATION_COLUMN in scenes else [])
    present = scenes[keep].copy()
    accepted = scenes[keep].copy()
    for band in bands:
        values = scenes[value_column(band)].astype("float32")
        present[band] = values
        accepted[band] = values.where(scenes[accepted_column(band)] == 1)
    return accepted, present


def aggregate_daily(scenes, bands, method=DEFAULT_DAILY_AGGREGATION):
    """One value per tree, day and band.

    Args:
        scenes: per-scene rows with date, treeid and one column per band (NaN
            where not usable), plus sun_elevation for max_sun_elevation.
        bands: band columns to aggregate.
        method: one of DAILY_AGGREGATION_METHODS.

    Returns:
        DataFrame indexed by (treeid, date) with one column per band. Each
        band is chosen independently, so on a day where one band was rejected
        in the best-lit scene its value comes from the next best scene.
    """
    if method == "mean":
        return scenes.groupby(["treeid", "date"])[list(bands)].mean()
    if method == "max_sun_elevation":
        if SUN_ELEVATION_COLUMN not in scenes:
            raise ValueError(
                f"Daily aggregation '{method}' needs a '{SUN_ELEVATION_COLUMN}' column, which this data lacks; "
                "use daily aggregation 'mean' instead."
            )
        daily = {}
        for band in bands:
            valid = scenes.loc[scenes[band].notna(), ["treeid", "date", SUN_ELEVATION_COLUMN, band]]
            best = valid.sort_values(SUN_ELEVATION_COLUMN, ascending=False).drop_duplicates(["treeid", "date"])
            daily[band] = best.set_index(["treeid", "date"])[band]
        return pd.DataFrame(daily)
    raise ValueError(f"Unknown daily aggregation '{method}'; expected one of {DAILY_AGGREGATION_METHODS}.")


def monthly_composites(daily, bands):
    """Mean daily value per tree and calendar month, across all years.

    Args:
        daily: DataFrame indexed by (treeid, date) with one column per band.

    Returns:
        DataFrame indexed by (treeid, month) with one column per band. Months
        with no daily value for a band are NaN; months with no daily value
        for any band are absent.
    """
    months = pd.DatetimeIndex(daily.index.get_level_values("date")).month
    return daily[list(bands)].groupby([daily.index.get_level_values("treeid"), months]).mean().rename_axis(["treeid", "month"])


def add_normalized_differences(composites, bands):
    """Add nd_<longer>_<shorter> for every band pair, from the composites."""
    indices = {}
    for band_a, band_b in normalized_difference_pairs(list(bands)):
        a, b = composites[band_a], composites[band_b]
        indices[normalized_difference_name(band_a, band_b)] = (b - a) / (b + a)
    return pd.concat([composites, pd.DataFrame(indices, index=composites.index)], axis=1)


def zscore_by_tree(composites):
    """Z-score each column across the months of each tree (sample SD, as R's scale())."""
    grouped = composites.groupby(level="treeid")
    return (composites - grouped.transform("mean")) / grouped.transform("std")


def to_wide(monthly, prefix):
    """(treeid, month) rows to one row per tree: <prefix>_<variable>_m<MM>.

    Every tree gets all 12 months; missing months are NaN.
    """
    wide = monthly.unstack("month")
    full_columns = pd.MultiIndex.from_product([monthly.columns, MONTHS])
    wide = wide.reindex(columns=full_columns)
    wide.columns = [f"{prefix}_{variable}_m{month:02d}" for variable, month in wide.columns]
    return wide


def composite_features(accepted_scenes, composite_set, daily_aggregation):
    """Raw and z-scored monthly composite features for one composite set.

    Returns:
        (features, daily): features has one row per tree with
        <set>_<variable>_m<MM> (raw) and <set>_z_<variable>_m<MM> (z-scored)
        columns; daily is the (treeid, date) daily table used.
    """
    scenes = select_window(accepted_scenes, composite_set)
    bands = list(composite_set.bands)
    daily = aggregate_daily(scenes, bands, daily_aggregation)
    monthly = add_normalized_differences(monthly_composites(daily, bands), bands)
    features = pd.concat(
        [to_wide(monthly, composite_set.name), to_wide(zscore_by_tree(monthly), f"{composite_set.name}_z")], axis=1
    )
    return features.astype("float32"), daily


def select_window(scenes, composite_set):
    """Scenes in the set's years (and 8-band scenes only, if required)."""
    years = scenes["date"].dt.year
    keep = (years >= composite_set.first_year) & (years <= composite_set.last_year)
    if composite_set.eight_band_scenes_only:
        keep &= scenes["is_eight_band"]
    return scenes[keep]


def summer_ndvi_by_year(daily, first_year, last_year):
    """Mean June-August NDVI per tree and year, as summer_ndvi_<YYYY>.

    Following Miller, NDVI is computed from the summer means of red and NIR.
    Only days with both red and NIR are used, so the two means share days.
    Years with no such summer day are NaN.
    """
    days = daily[["red", "nir"]].dropna()
    dates = pd.DatetimeIndex(days.index.get_level_values("date"))
    in_summer = dates.month.isin(SUMMER_MONTHS) & (dates.year >= first_year) & (dates.year <= last_year)
    days = days[in_summer]
    means = days.groupby([days.index.get_level_values("treeid"), dates[in_summer].year]).mean()
    ndvi = ((means["nir"] - means["red"]) / (means["nir"] + means["red"])).unstack()
    ndvi = ndvi.reindex(columns=range(first_year, last_year + 1))
    ndvi.columns = [f"summer_ndvi_{year}" for year in ndvi.columns]
    return ndvi.astype("float32")


def daily_counts(accepted, present, composite_set):
    """Days with a present and an accepted value, per tree, month and band.

    Returns:
        DataFrame indexed by (treeid, month) with columns
        <set>_<band>_days_present and <set>_<band>_days_accepted.
    """
    bands = list(composite_set.bands)
    counts = {}
    for label, scenes in (("present", present), ("accepted", accepted)):
        window = select_window(scenes, composite_set)
        has_value = window.groupby(["treeid", "date"])[bands].count().gt(0)
        months = pd.DatetimeIndex(has_value.index.get_level_values("date")).month
        per_month = has_value.groupby([has_value.index.get_level_values("treeid"), months]).sum()
        for band in bands:
            counts[f"{composite_set.name}_{band}_days_{label}"] = per_month[band]
    table = pd.DataFrame(counts).fillna(0).astype("int32")
    return table.rename_axis(["treeid", "month"])


def scene_counts(accepted, present, composite_set):
    """Scene values present and accepted, per band, year and month (citywide totals)."""
    rows = []
    for label, scenes in (("present", present), ("accepted", accepted)):
        window = select_window(scenes, composite_set)
        grouped = window.groupby([window["date"].dt.year.rename("year"), window["date"].dt.month.rename("month")])
        counts = grouped[list(composite_set.bands)].count()
        counts = counts.melt(ignore_index=False, var_name="band", value_name="scene_values").reset_index()
        counts["kind"] = label
        rows.append(counts)
    table = pd.concat(rows)
    table.insert(0, "composite_set", composite_set.name)
    return table


def accepted_dates(accepted, composite_set):
    """(band, date) pairs with at least one accepted value, for citywide date coverage."""
    window = select_window(accepted, composite_set)
    has_value = window.groupby("date")[list(composite_set.bands)].count().gt(0)
    pairs = has_value.melt(ignore_index=False, var_name="band", value_name="has_value").reset_index()
    pairs = pairs[pairs.has_value].drop(columns="has_value")
    pairs.insert(0, "composite_set", composite_set.name)
    return pairs


def process_trees(
    scenes,
    composite_sets=DEFAULT_COMPOSITE_SETS,
    daily_aggregation=DEFAULT_DAILY_AGGREGATION,
    ndvi_years=DEFAULT_NDVI_YEARS,
):
    """All features and data-loss counts for a set of complete tree time series.

    Args:
        scenes: per-scene rows (see source_columns) for whole trees: every
            scene of each tree must be included.
        composite_sets: CompositeSet definitions.
        daily_aggregation: one of DAILY_AGGREGATION_METHODS.
        ndvi_years: (first, last) years for summer NDVI.

    Returns:
        dict with
          features: one row per tree (index treeid): monthly composites (raw
            and z-scored) for each set, and summer NDVI per year;
          daily_counts: per tree and month, days present and accepted for
            each set and band;
          scene_counts: citywide scene values present and accepted per set,
            band, year and month;
          accepted_dates: (set, band, date) with an accepted value.
    """
    scenes = scenes.copy()
    scenes["date"] = pd.to_datetime(scenes["date"])
    is_eight_band = scenes[value_column(EIGHT_BAND_MARKER)].notna()
    accepted, present = mask_unaccepted(scenes, EIGHT_BANDS)
    accepted["is_eight_band"] = is_eight_band.to_numpy()
    present["is_eight_band"] = is_eight_band.to_numpy()

    feature_tables, count_tables, scene_tables, date_tables = [], [], [], []
    for composite_set in composite_sets:
        features, daily = composite_features(accepted, composite_set, daily_aggregation)
        feature_tables.append(features)
        count_tables.append(daily_counts(accepted, present, composite_set))
        scene_tables.append(scene_counts(accepted, present, composite_set))
        date_tables.append(accepted_dates(accepted, composite_set))

    # Summer NDVI uses red and NIR from all scenes (4-band and 8-band), as
    # Miller's NDVI filter used the 4-band imagery.
    first_year, last_year = ndvi_years
    ndvi_window = CompositeSet("ndvi", ("red", "nir"), first_year, last_year, eight_band_scenes_only=False)
    all_scene_daily = aggregate_daily(select_window(accepted, ndvi_window), ["red", "nir"], daily_aggregation)
    feature_tables.append(summer_ndvi_by_year(all_scene_daily, first_year, last_year))

    tree_ids = pd.Index(np.unique(scenes["treeid"]), name="treeid")
    features = pd.concat([table.reindex(tree_ids) for table in feature_tables], axis=1)
    return {
        "features": features,
        "daily_counts": pd.concat(count_tables, axis=1).fillna(0).astype("int32"),
        "scene_counts": pd.concat(scene_tables, ignore_index=True),
        "accepted_dates": pd.concat(date_tables, ignore_index=True),
    }


# ---------------------------------------------------------------------------
# Flexible temporal compositing (for window-length and year-count tests).
#
# A "period" is either a calendar month ("month", 12 periods) or a fixed bin
# of N days of the year (N an integer; 365 // N periods, the last bin absorbing
# the remaining days). Composites are means of daily values per period,
# pooled across the years of a window. Features are then built from a
# trees x periods x bands array ("cube"), optionally after filling empty
# periods by circular interpolation.
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class TemporalConfig:
    """Years and period length for one composite variant."""

    name: str
    four_band_years: tuple  # (first, last)
    eight_band_years: tuple  # (first, last)
    period: object  # "month" or a number of days


def period_count(period):
    return 12 if period == "month" else 365 // int(period)


def period_of_year(dates, period):
    """Period number (1-based) of each date."""
    dates = pd.DatetimeIndex(dates)
    if period == "month":
        return np.asarray(dates.month)
    days = int(period)
    return np.minimum((np.asarray(dates.day_of_year) - 1) // days, period_count(period) - 1) + 1


def period_composites(daily, bands, period, first_year, last_year):
    """Mean daily value per tree and period, over daily rows within the years.

    Args:
        daily: DataFrame indexed by (treeid, date), one column per band.

    Returns:
        DataFrame indexed by (treeid, period).
    """
    dates = pd.DatetimeIndex(daily.index.get_level_values("date"))
    keep = (dates.year >= first_year) & (dates.year <= last_year)
    selected = daily.loc[keep, list(bands)]
    periods = period_of_year(dates[keep], period)
    return selected.groupby([selected.index.get_level_values("treeid"), periods]).mean().rename_axis(["treeid", "period"])


def band_column(set_name, band, period_number):
    return f"{set_name}_{band}_p{period_number:02d}"


def wide_band_composites(composites, set_name, period):
    """(treeid, period) band composites to one row per tree, all periods present."""
    wide = composites.unstack("period")
    count = period_count(period)
    wide = wide.reindex(columns=pd.MultiIndex.from_product([composites.columns, range(1, count + 1)]))
    wide.columns = [band_column(set_name, band, number) for band, number in wide.columns]
    return wide.astype("float32")


def band_cube(wide, set_name, bands, count):
    """trees x periods x bands array from wide band-composite columns."""
    columns = [band_column(set_name, band, number) for number in range(1, count + 1) for band in bands]
    return wide[columns].to_numpy("float32").reshape(len(wide), count, len(bands))


def fill_gaps_circular(cube):
    """Fill empty periods by linear interpolation around the year (December wraps to January).

    Each tree and band is filled independently. Series with no value at all
    stay empty.

    Returns:
        (filled cube, share of values that were filled).
    """
    filled = cube.copy()
    count = cube.shape[1]
    positions = np.arange(count)
    missing = np.isnan(cube)
    trees, bands = np.nonzero(missing.any(axis=1) & ~missing.all(axis=1))
    for tree, band in zip(trees, bands):
        series = cube[tree, :, band]
        valid = ~np.isnan(series)
        # Repeat the valid points one year before and after, for wrap-around.
        known_x = np.concatenate([positions[valid] - count, positions[valid], positions[valid] + count])
        known_y = np.tile(series[valid], 3)
        filled[tree, ~valid, band] = np.interp(positions[~valid], known_x, known_y)
    return filled, float(missing.mean() - np.isnan(filled).mean())


def cube_features(cube, set_name, bands):
    """Z-scored band and normalized-difference features from a cube.

    As in the monthly pipeline: indices from the period composites, then
    every band and index z-scored across each tree's periods (sample SD,
    ignoring empty periods).

    Returns:
        float32 array (trees x features) and the feature names
        <set>_z_<variable>_p<NN>.
    """
    variables = {band: cube[:, :, i] for i, band in enumerate(bands)}
    for band_a, band_b in normalized_difference_pairs(list(bands)):
        a, b = variables[band_a], variables[band_b]
        variables[normalized_difference_name(band_a, band_b)] = (b - a) / (b + a)
    count = cube.shape[1]
    blocks, names = [], []
    # Trees with an empty band give all-NaN rows; their features stay NaN.
    with np.errstate(invalid="ignore", divide="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for name, values in variables.items():
            mean = np.nanmean(values, axis=1, keepdims=True)
            std = np.nanstd(values, axis=1, ddof=1, keepdims=True)
            blocks.append(((values - mean) / std).astype("float32"))
            names += [f"{set_name}_z_{name}_p{number:02d}" for number in range(1, count + 1)]
    return np.concatenate(blocks, axis=1), names
