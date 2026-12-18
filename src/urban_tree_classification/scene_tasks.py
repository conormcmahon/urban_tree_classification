"""Split the per-scene sample dataset into memory-bounded tasks, and read them.

The per-scene dataset is a hive-partitioned parquet directory in which each
file holds complete trees (every scene of each tree). Tasks are groups of
whole trees from one file with at most about max_rows scene rows, so a
worker's memory stays bounded however large the file.
"""

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from urban_tree_classification import planetscope

# The largest file (~8M rows) peaked at ~5 GB processed in one piece; tasks of
# 2M rows peak at about 2 GB.
MAX_ROWS_PER_TASK = 2_000_000


def plan_tasks(files, max_rows=MAX_ROWS_PER_TASK, wanted_tree_ids=None):
    """Split files into tasks of whole trees with at most about max_rows rows each.

    Args:
        files: parquet file paths.
        max_rows: target maximum scene rows per task.
        wanted_tree_ids: optional collection of tree ids; other trees are skipped.

    Returns:
        list of (path, tree id array) tasks, largest first.
    """
    wanted = None if wanted_tree_ids is None else pd.Index(np.unique(np.asarray(wanted_tree_ids)))
    tasks = []
    for path in files:
        tree_ids = pq.read_table(path, columns=["treeid"]).column("treeid").to_pandas()
        rows_per_tree = tree_ids.value_counts().sort_index()
        if wanted is not None:
            rows_per_tree = rows_per_tree[rows_per_tree.index.isin(wanted)]
        if rows_per_tree.empty:
            continue
        chunk_numbers = (rows_per_tree.cumsum() - 1) // max_rows
        for _, chunk in rows_per_tree.groupby(chunk_numbers.to_numpy()):
            tasks.append((str(path), chunk.index.to_numpy(), int(chunk.sum())))
    tasks.sort(key=lambda task: task[2], reverse=True)
    return [(path, tree_ids) for path, tree_ids, _ in tasks]


def read_scenes(path, tree_ids, first_year, last_year):
    """Per-scene rows of the given trees within the years, compactly typed.

    Reflectance is read as float32 and acceptance flags as int8 (missing flags
    become 0, not accepted). Includes sun_elevation if the file has it.
    """
    has_sun_elevation = planetscope.SUN_ELEVATION_COLUMN in pq.read_schema(path).names
    table = pq.read_table(
        path,
        columns=planetscope.source_columns(include_sun_elevation=has_sun_elevation),
        filters=[
            ("date", ">=", pd.Timestamp(f"{first_year}-01-01").date()),
            ("date", "<=", pd.Timestamp(f"{last_year}-12-31").date()),
            ("treeid", "in", np.asarray(tree_ids).tolist()),
        ],
    )
    scenes = table.to_pandas()
    del table
    for band in planetscope.EIGHT_BANDS:
        scenes[planetscope.value_column(band)] = scenes[planetscope.value_column(band)].astype("float32")
        scenes[planetscope.accepted_column(band)] = scenes[planetscope.accepted_column(band)].fillna(0).astype("int8")
    return scenes
