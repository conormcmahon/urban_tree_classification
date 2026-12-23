"""Pooled vs per-year (unpooled) PlanetScope features.

Pooled features average every year of a window into each period (the
current approach). Per-year features keep each year's composites as
separate predictors, so one-year anomalies that separate genera (e.g.
delayed spring green-up in Platanus during sycamore anthracnose outbreaks)
are not averaged away. This script compares, for the PlanetScope + LiDAR
genus classifier:
  pooled: one composite per period over all years of the window;
  per-year: one composite per period and year, each year's features
      z-scored within that year (per tree, across its periods);
  pooled + per-year: both sets together;
  pooled 10-day + per-year monthly: the best pooled set from the temporal
      experiments plus compact per-year features.
for the 8-year window (4b 2018-2025, 8b 2021-2025) and the 3-year window
(2023-2025), at monthly and 14-day periods. Empty periods are filled by
circular interpolation within each composite (planetscope.fill_gaps_circular);
a tree with no value at all in a year keeps NaN features for that year.

Crowns, the NDVI filter and the folds (5-fold, grouped by square spatial
tiles) are those of run_temporal_experiments.py.

Inputs: as run_temporal_experiments.py (composites from
build_temporal_composites.py, including single-year configs).
Outputs (in --output): year_pooling.csv, year_pooling_per_genus.csv,
year_pooling_gaps.csv and year_pooling_report.md.

Usage:
    uv run python scripts/run_year_pooling_experiments.py
"""

import argparse
import pathlib
import time
import warnings

import numpy as np
import pandas as pd

from urban_tree_classification import genus_model, planetscope, temporal_features, training_table
from urban_tree_classification.reporting import markdown_table

DEFAULT_LABELS = "/mnt/e/Philadelphia/LiDAR/outputs/philadelphia_crown_labels.parquet"
DEFAULT_METRICS = "/mnt/e/Philadelphia/LiDAR/outputs/philadelphia_crown_metrics.parquet"
DEFAULT_POLYGONS = "/mnt/e/Philadelphia/LiDAR/uvm_polygons_philadelphia_2022.gpkg"
DEFAULT_PLANETSCOPE = "/mnt/e/Philadelphia/LiDAR/outputs/classification/planetscope/planetscope_features.parquet"
DEFAULT_COMPOSITES = "/mnt/e/Philadelphia/LiDAR/outputs/classification/temporal_composites"
DEFAULT_OUTPUT = "/mnt/e/Philadelphia/LiDAR/outputs/classification/year_pooling"

SETS = temporal_features.SETS

# name: (first year, last year). 8-band features never start before 2021.
WINDOWS = {"2023-2025": (2023, 2025), "2018-2025": (2018, 2025)}

# Each experiment is a list of feature blocks: ("pooled" | "per-year", period).
EXPERIMENTS = {
    "pooled": lambda period: [("pooled", period)],
    "per-year": lambda period: [("per-year", period)],
    "pooled + per-year": lambda period: [("pooled", period), ("per-year", period)],
}
EXTRA_EXPERIMENTS = {"pooled 10-day + per-year monthly": [("pooled", 10), ("per-year", "month")]}
PERIODS = ("month", 14)
# Shorter periods: pooled and per-year only (pooled + per-year gained little
# at 14 days and would be the largest runs, ~15,000 features).
SHORT_PERIODS = (10, 7)


def parse_arguments():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--labels", default=DEFAULT_LABELS)
    parser.add_argument("--metrics", default=DEFAULT_METRICS)
    parser.add_argument("--polygons", default=DEFAULT_POLYGONS)
    parser.add_argument("--planetscope", default=DEFAULT_PLANETSCOPE, help="Main feature table (for the NDVI filter).")
    parser.add_argument("--composites", default=DEFAULT_COMPOSITES)
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    parser.add_argument("--tile-size-m", type=float, default=genus_model.DEFAULT_TILE_SIZE_M)
    parser.add_argument("--resume", action="store_true", help="Keep finished runs in year_pooling.csv; run the rest.")
    return parser.parse_args()


def composite_gaps(composites_directory, tree_ids):
    """Share of values empty (before gap filling) in every composite the experiments use."""
    used = set()
    for window, _, _, blocks in experiment_list():
        first, last = WINDOWS[window]
        for kind, period in blocks:
            used |= {(f"{window}", period)} if kind == "pooled" else {(f"{y}-{y}", period) for y in range(first, last + 1)}
    rows = []
    for years, period in sorted(used, key=str):
        composites = pd.read_parquet(composites_directory / f"composites_{years}_{period}.parquet").reindex(tree_ids)
        row = {"composite": years, "period": period}
        for name, bands in SETS.items():
            cube = planetscope.band_cube(composites, name, bands, planetscope.period_count(period))
            row[f"{name}_share_values_empty"] = float(np.isnan(cube).mean())
            row[f"{name}_share_trees_with_gaps"] = float(np.isnan(cube).any(axis=(1, 2)).mean())
        rows.append(row)
    return pd.DataFrame(rows)


def experiment_list():
    """(window, experiment name, period label, blocks), cheapest first."""
    runs = []
    for period in PERIODS:
        for window in WINDOWS:
            for name, blocks in EXPERIMENTS.items():
                runs.append((window, name, str(period), blocks(period)))
    for window in WINDOWS:
        for name, blocks in EXTRA_EXPERIMENTS.items():
            runs.append((window, name, "mixed", blocks))
    for period in SHORT_PERIODS:
        for window in WINDOWS:
            for name in ("pooled", "per-year"):
                runs.append((window, name, str(period), EXPERIMENTS[name](period)))
    return runs


def main():
    arguments = parse_arguments()
    output_directory = pathlib.Path(arguments.output)
    output_directory.mkdir(parents=True, exist_ok=True)
    composites_directory = pathlib.Path(arguments.composites)
    warnings.filterwarnings("ignore", message="y_pred contains classes not in y_true")

    table, genera, funnel = training_table.build_training_table(
        arguments.labels, arguments.metrics, arguments.polygons, arguments.planetscope, planetscope_columns=[]
    )
    genus_codes = pd.Categorical(table.genus, categories=genera).codes.astype(int)
    table["cv_tile"] = genus_model.grid_tiles(table.x_m, table.y_m, arguments.tile_size_m)
    folds = genus_model.tile_folds(genus_codes, table.cv_tile.to_numpy())
    lidar = table[training_table.LIDAR_FEATURES].to_numpy("float32")
    tree_ids = table.tree_id.to_numpy()
    print(f"{len(table)} crowns, {len(genera)} genera", flush=True)

    rows, genus_rows = [], []
    if arguments.resume and (output_directory / "year_pooling.csv").exists():
        rows = pd.read_csv(output_directory / "year_pooling.csv", dtype={"period": str}).to_dict("records")
        genus_rows = pd.read_csv(output_directory / "year_pooling_per_genus.csv", dtype={"period": str}).to_dict("records")
    done = {(row["window"], row["features"], str(row["period"])) for row in rows}
    feature_file = output_directory / "features_temporary.npy"
    for window, name, period_label, blocks in experiment_list():
        if (window, name, period_label) in done:
            continue
        started = time.time()
        features, _ = temporal_features.write_feature_matrix(
            feature_file,
            [temporal_features.Block(kind, period, *WINDOWS[window]) for kind, period in blocks],
            composites_directory,
            tree_ids,
            leading=lidar,
        )
        predicted = genus_model.cross_validated_predictions(features, genus_codes, folds)
        description = {"window": window, "features": name, "period": period_label, "feature_count": features.shape[1]}
        rows.append({**description, **genus_model.scores(genus_codes, predicted)})
        per_genus = genus_model.per_genus_scores(genus_codes, predicted, genera)
        genus_rows += [{**description, **row} for row in per_genus.to_dict("records")]
        print(
            f"  {window} {name:34s} {period_label:6s} {features.shape[1]:5d} features  "
            f"OA {rows[-1]['overall_accuracy']:.3f}  BA {rows[-1]['balanced_accuracy']:.3f}  ({(time.time() - started) / 60:.1f} min)",
            flush=True,
        )
        del features
        feature_file.unlink()
        pd.DataFrame(rows).to_csv(output_directory / "year_pooling.csv", index=False)
        pd.DataFrame(genus_rows).to_csv(output_directory / "year_pooling_per_genus.csv", index=False)
    gaps = composite_gaps(composites_directory, tree_ids)
    gaps.to_csv(output_directory / "year_pooling_gaps.csv", index=False)

    results = pd.DataFrame(rows)
    per_genus = pd.DataFrame(genus_rows)
    genus_f1 = per_genus.pivot_table(index="genus", columns=["window", "features", "period"], values="f1")
    genus_f1.columns = [" / ".join(map(str, column)) for column in genus_f1.columns]
    genus_f1 = genus_f1.reindex(genera).reset_index()
    lines = [
        "# Pooled vs per-year PlanetScope features (PlanetScope + LiDAR)",
        "",
        f"{len(table)} crowns, {len(genera)} genera (chance balanced accuracy {1 / len(genera):.3f}); "
        f"5-fold cross-validation grouped by {arguments.tile_size_m:g} m tiles; XGBoost, balanced class weights. "
        "Pooled: each period averaged over all years of the window. Per-year: each year's periods kept as "
        "separate features, z-scored within the year. 8-band features start in 2021.",
        "",
        markdown_table(results),
        "",
        "## Share of composite values empty before gap filling",
        "",
        markdown_table(gaps, float_format="{:.4f}"),
        "",
        "## Per-genus F1",
        "",
        markdown_table(genus_f1),
        "",
    ]
    (output_directory / "year_pooling_report.md").write_text("\n".join(lines))
    print(f"Wrote {output_directory / 'year_pooling_report.md'}")


if __name__ == "__main__":
    main()
