# urban_tree_classification
Classify individual urban trees using PlanetScope time series, aerial LiDAR, and possibly additional datasets.

LiDAR crown metrics and crown labels come from the companion `urban_lidar_processing` package. This repository reads its outputs (parquet files) but does not import it.

## Layout

- `src/urban_tree_classification/`
  - `planetscope.py`: per-scene tree samples to Miller et al. (2026)-style features. Steps:
    1. drop each band's value where its normalization wasn't accepted;
    2. aggregate scenes to one value per tree and day;
    3. average by calendar month across years;
    4. add band-pair normalized differences;
    5. z-score each band and index per tree.

    It also computes summer NDVI per year.
  - `training_table.py`: joins crown labels, LiDAR crown metrics, crown size and PlanetScope features; applies the summer NDVI filter.
  - `genus_model.py`: gradient boosting genus classifier, cross-validation grouped by a square spatial grid (default 1 km tiles) and scores.
- `scripts/`
  - `build_planetscope_features.py`: builds the per-tree feature table and a data-loss report.
  - `run_genus_classifier.py`: feature-set comparison and tree-size sensitivity tests.
- `notes/open_issues.md`: running list of shortcuts and ideas to revisit.
- `tests/`: unit tests (`uv run pytest`).

## Usage

```bash
uv sync
uv run python scripts/build_planetscope_features.py --daily-aggregation mean   # no sun elevation in current samples
uv run python scripts/run_genus_classifier.py
```

Default paths point to the Philadelphia data on `/mnt/e/Philadelphia/LiDAR/`; each script's `--help` lists its inputs and outputs.
