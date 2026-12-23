"""Classifier features from the period composites of build_temporal_composites.py.

A feature block is either:
  pooled: one composite per period over all years of a window (the
      composites_<first>-<last>_<period>.parquet table), or
  per-year: one composite per period for each year (composites_<Y>-<Y>_...),
      each year's features z-scored within that year.
For each composite: optional gap filling (circular interpolation,
planetscope.fill_gaps_circular), then band-pair indices and per-tree
z-scores (planetscope.cube_features). 8-band features are used only from
2021 (too few 8-band scenes before).

Feature names are <set>[_<year>]_z_<variable>_p<NN>, e.g. 4b_2019_z_nd_nir_red_p08.

Matrices are written block by block to an on-disk .npy and returned
memory-mapped, because per-year matrices reach several GB.
"""

import dataclasses

import numpy as np
import pandas as pd

from urban_tree_classification import planetscope

SETS = {"4b": planetscope.FOUR_BANDS, "8b": planetscope.EIGHT_BANDS}
FIRST_EIGHT_BAND_YEAR = 2021


@dataclasses.dataclass(frozen=True)
class Block:
    """One feature block.

    kind: "pooled" or "per-year".
    period: "month" or a number of days.
    first_year, last_year: the window. A pooled block reads the composite
        named for the window (e.g. 2018-2025, whose 8-band part starts 2021).
    fill_gaps: interpolate empty periods (True) or leave them NaN.
    sets: which band sets ("4b", "8b").
    """

    kind: str
    period: object
    first_year: int
    last_year: int
    fill_gaps: bool = True
    sets: tuple = ("4b", "8b")


def variables_per_period(set_name):
    """Bands plus band-pair indices of a set (10 for 4b, 36 for 8b)."""
    bands = list(SETS[set_name])
    return len(bands) + len(planetscope.normalized_difference_pairs(bands))


def _composites(block):
    """(composite name, year suffix, sets) for each composite the block reads."""
    if block.kind == "pooled":
        return [(f"{block.first_year}-{block.last_year}", "", block.sets)]
    parts = []
    for year in range(block.first_year, block.last_year + 1):
        sets = tuple(name for name in block.sets if name == "4b" or year >= FIRST_EIGHT_BAND_YEAR)
        if sets:
            parts.append((f"{year}-{year}", f"_{year}", sets))
    return parts


def feature_count(block):
    count = planetscope.period_count(block.period)
    return sum(variables_per_period(name) * count for _, _, sets in _composites(block) for name in sets)


def composite_features(path, tree_ids, period, set_names, suffix="", fill_gaps=True):
    """Features of one composite table, rows aligned to tree_ids.

    Returns:
        (float32 array, feature names).
    """
    composites = pd.read_parquet(path).reindex(tree_ids)
    count = planetscope.period_count(period)
    arrays, names = [], []
    for name in set_names:
        cube = planetscope.band_cube(composites, name, SETS[name], count)
        if fill_gaps:
            cube, _ = planetscope.fill_gaps_circular(cube)
        features, feature_names = planetscope.cube_features(cube, f"{name}{suffix}", SETS[name])
        arrays.append(features)
        names += feature_names
    return np.concatenate(arrays, axis=1), names


def block_parts(block, composites_directory, tree_ids):
    """Yield (array, names) for each composite of a block, one at a time."""
    for composite, suffix, sets in _composites(block):
        yield composite_features(
            composites_directory / f"composites_{composite}_{block.period}.parquet",
            tree_ids,
            block.period,
            sets,
            suffix,
            block.fill_gaps,
        )


def write_feature_matrix(path, blocks, composites_directory, tree_ids, leading=None, leading_names=()):
    """Write features (optional leading columns, e.g. LiDAR, then each block) to an on-disk .npy.

    Args:
        path: .npy file to write (overwritten).
        blocks: list of Block.
        composites_directory: pathlib.Path of the composite tables.
        tree_ids: tree id per row.
        leading: optional 2-D array placed first (e.g. LiDAR metrics).
        leading_names: names of the leading columns.

    Returns:
        (read-only memory-mapped float32 matrix, list of feature names).
    """
    leading_width = 0 if leading is None else leading.shape[1]
    width = leading_width + sum(feature_count(block) for block in blocks)
    matrix = np.lib.format.open_memmap(path, mode="w+", dtype="float32", shape=(len(tree_ids), width))
    names = list(leading_names)
    if leading is not None:
        matrix[:, :leading_width] = leading
    column = leading_width
    for block in blocks:
        for part, part_names in block_parts(block, composites_directory, tree_ids):
            matrix[:, column : column + part.shape[1]] = part
            names += part_names
            column += part.shape[1]
    if column != width:
        raise RuntimeError(f"Wrote {column} feature columns, expected {width}.")
    matrix.flush()
    del matrix
    return np.load(path, mmap_mode="r"), names
