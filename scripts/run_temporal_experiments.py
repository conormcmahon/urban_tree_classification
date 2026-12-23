"""Temporal sensitivity: how many years, and how short a compositing period?

For each composite configuration from build_temporal_composites.py (a year
window and a period length: calendar month or 14/10/7-day bins), builds
Miller-style features (band-pair indices and per-tree z-scores) and
cross-validates the PlanetScope + LiDAR genus classifier on the same crowns
as run_genus_classifier.py (labeled common-genus crowns passing the 2018-2025
summer NDVI filter), with the same spatial-tile-grouped folds.

Shorter periods and fewer years leave some periods empty. Three ways of
handling them are compared wherever gaps occur:
  fill gaps: linear interpolation between neighbouring periods, around the
      year (planetscope.fill_gaps_circular), before indices and z-scores;
  leave missing: empty periods stay NaN (gradient boosting handles them);
  drop trees: train only on trees with no empty period and score only
      those (the fill-gaps model is scored on the same trees for comparison).

Inputs: the same as run_genus_classifier.py, plus --composites (the output
directory of build_temporal_composites.py).
Outputs (in --output): temporal_experiments.csv, gap_summary.csv and
temporal_experiments_report.md.

Usage:
    uv run python scripts/run_temporal_experiments.py
"""

import argparse
import pathlib
import time
import warnings

import numpy as np
import pandas as pd

from urban_tree_classification import genus_model, planetscope, training_table
from urban_tree_classification.reporting import markdown_table

DEFAULT_LABELS = "/mnt/e/Philadelphia/LiDAR/outputs/philadelphia_crown_labels.parquet"
DEFAULT_METRICS = "/mnt/e/Philadelphia/LiDAR/outputs/philadelphia_crown_metrics.parquet"
DEFAULT_POLYGONS = "/mnt/e/Philadelphia/LiDAR/uvm_polygons_philadelphia_2022.gpkg"
DEFAULT_PLANETSCOPE = "/mnt/e/Philadelphia/LiDAR/outputs/classification/planetscope/planetscope_features.parquet"
DEFAULT_COMPOSITES = "/mnt/e/Philadelphia/LiDAR/outputs/classification/temporal_composites"
DEFAULT_OUTPUT = "/mnt/e/Philadelphia/LiDAR/outputs/classification/temporal_experiments"

SETS = {"4b": planetscope.FOUR_BANDS, "8b": planetscope.EIGHT_BANDS}

# Run the leave-missing and drop-trees variants only if at least this share
# of trees has an empty period.
MIN_SHARE_WITH_GAPS = 0.001
# ...and the drop-trees variant only if at least this many gap-free trees remain.
MIN_TREES_WITHOUT_GAPS = 5000


def parse_arguments():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--labels", default=DEFAULT_LABELS)
    parser.add_argument("--metrics", default=DEFAULT_METRICS)
    parser.add_argument("--polygons", default=DEFAULT_POLYGONS)
    parser.add_argument("--planetscope", default=DEFAULT_PLANETSCOPE, help="Main feature table (for the NDVI filter).")
    parser.add_argument("--composites", default=DEFAULT_COMPOSITES)
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--tile-size-m",
        type=float,
        default=genus_model.DEFAULT_TILE_SIZE_M,
        help="Side of the square spatial tiles that group cross-validation folds (default: %(default)s m).",
    )
    parser.add_argument("--configs", nargs="*", default=None, help="Run only these config names.")
    return parser.parse_args()


def load_cubes(composites_path, tree_ids, period):
    """trees x periods x bands arrays per set, rows aligned to tree_ids."""
    composites = pd.read_parquet(composites_path).reindex(tree_ids)
    count = planetscope.period_count(period)
    return {name: planetscope.band_cube(composites, name, bands, count) for name, bands in SETS.items()}


def features_from_cubes(cubes, lidar, fill_gaps):
    """PlanetScope z-scored features (+ LiDAR) and the share of values filled."""
    blocks, filled_shares = [lidar], []
    for name, cube in cubes.items():
        if fill_gaps:
            cube, share = planetscope.fill_gaps_circular(cube)
            filled_shares.append(share)
        features, _ = planetscope.cube_features(cube, name, SETS[name])
        blocks.append(features)
    return np.concatenate(blocks, axis=1), (np.mean(filled_shares) if filled_shares else 0.0)


def gap_summary(cubes):
    """Share of trees with any empty period, and share of empty values, per set."""
    row = {}
    for name, cube in cubes.items():
        empty = np.isnan(cube)
        row[f"{name}_share_trees_with_gaps"] = empty.any(axis=(1, 2)).mean()
        row[f"{name}_share_values_empty"] = empty.mean()
    any_gap = np.zeros(next(iter(cubes.values())).shape[0], bool)
    for cube in cubes.values():
        any_gap |= np.isnan(cube).any(axis=(1, 2))
    row["share_trees_with_gaps"] = any_gap.mean()
    return row, ~any_gap


def run_config(config, table, genus_codes, folds, lidar, composites_directory):
    """All variants for one configuration; returns (result rows, gap row)."""
    cubes = load_cubes(composites_directory / f"composites_{config['name']}.parquet", table.tree_id.to_numpy(), config["period"])
    gaps, complete = gap_summary(cubes)
    description = {
        "config": config["name"],
        "years_4b": f"{config['four_band_first']}-{config['four_band_last']}",
        "years_8b": f"{config['eight_band_first']}-{config['eight_band_last']}",
        "period": config["period"],
        "periods_per_year": planetscope.period_count(config["period"]),
    }
    rows = []

    def add(variant, predicted, evaluated, mask, features, filled=np.nan):
        rows.append(
            {
                **description,
                "variant": variant,
                "evaluated_on": evaluated,
                "features": features.shape[1],
                "share_values_filled": filled,
                **genus_model.scores(genus_codes[mask], predicted[mask]),
            }
        )

    started = time.time()
    filled_features, filled_share = features_from_cubes(cubes, lidar, fill_gaps=True)
    filled_predicted = genus_model.cross_validated_predictions(filled_features, genus_codes, folds)
    every_crown = np.ones(len(table), bool)
    add("fill gaps", filled_predicted, "all crowns", every_crown, filled_features, filled_share)

    if gaps["share_trees_with_gaps"] >= MIN_SHARE_WITH_GAPS:
        del filled_features
        raw_features, _ = features_from_cubes(cubes, lidar, fill_gaps=False)
        missing_predicted = genus_model.cross_validated_predictions(raw_features, genus_codes, folds)
        add("leave missing", missing_predicted, "all crowns", every_crown, raw_features)
        # Dropping trees is only testable while enough gap-free trees remain.
        if complete.sum() >= MIN_TREES_WITHOUT_GAPS:
            dropped_predicted = genus_model.cross_validated_predictions(raw_features, genus_codes, folds, train_mask=complete)
            add("drop trees", dropped_predicted, "trees without gaps", complete, raw_features)
            add("fill gaps", filled_predicted, "trees without gaps", complete, raw_features, filled_share)
            add("leave missing", missing_predicted, "trees without gaps", complete, raw_features)
    print(
        f"  {config['name']:22s} gaps in {gaps['share_trees_with_gaps']:.1%} of trees; "
        f"fill-gaps balanced accuracy {rows[0]['balanced_accuracy']:.3f} ({time.time() - started:.0f} s)",
        flush=True,
    )
    return rows, {**description, **gaps}


def write_report(output_directory, results, gaps, funnel_crowns, tile_size_m):
    main = results[results.evaluated_on == "all crowns"].pivot_table(
        index=["config", "years_4b", "years_8b", "periods_per_year"], columns="variant", values="balanced_accuracy"
    ).reset_index()
    subset = results[results.evaluated_on == "trees without gaps"]
    subset = subset.pivot_table(index=["config", "crowns"], columns="variant", values="balanced_accuracy").reset_index()
    lines = [
        "# Temporal sensitivity: year window and compositing period (PlanetScope + LiDAR)",
        "",
        f"{funnel_crowns} crowns (labeled, 15 common genera, summer NDVI > 0.3 every year 2018-2025), "
        f"5-fold cross-validation grouped by {tile_size_m:g} m spatial tiles, XGBoost, balanced class weights. Scores are balanced accuracy "
        "(chance 0.067) unless noted; full scores in temporal_experiments.csv.",
        "Periods: calendar months (12/year) or fixed bins of 14, 10 or 7 days (26, 36, 52/year), each averaged "
        "across the years of the window. 8-band data starts in 2021 in the 8-year window.",
        "",
        "## Balanced accuracy, all crowns",
        "",
        markdown_table(main),
        "",
        "## Empty periods",
        "",
        "Share of trees with at least one empty period (in either set), and share of all period-band values empty.",
        "",
        markdown_table(gaps),
        "",
        "## Gap handling, scored on trees without gaps only",
        "",
        "'drop trees' trains only on trees with no empty period; the other variants train on all trees. "
        "All are scored on the same gap-free trees.",
        "",
        markdown_table(subset),
        "",
    ]
    (output_directory / "temporal_experiments_report.md").write_text("\n".join(lines))


def main():
    arguments = parse_arguments()
    output_directory = pathlib.Path(arguments.output)
    output_directory.mkdir(parents=True, exist_ok=True)
    composites_directory = pathlib.Path(arguments.composites)
    warnings.filterwarnings("ignore", message="y_pred contains classes not in y_true")

    table, genera, funnel = training_table.build_training_table(
        arguments.labels, arguments.metrics, arguments.polygons, arguments.planetscope, planetscope_columns=[]
    )
    print(funnel.to_string(index=False))
    genus_codes = pd.Categorical(table.genus, categories=genera).codes.astype(int)
    table["cv_tile"] = genus_model.grid_tiles(table.x_m, table.y_m, arguments.tile_size_m)
    folds = genus_model.tile_folds(genus_codes, table.cv_tile.to_numpy())
    lidar = table[training_table.LIDAR_FEATURES].to_numpy("float32")

    configs = pd.read_csv(composites_directory / "configs.csv").to_dict("records")
    for config in configs:
        config["period"] = config["period"] if config["period"] == "month" else int(config["period"])
    if arguments.configs:
        configs = [c for c in configs if c["name"] in arguments.configs]

    all_rows, gap_rows = [], []
    for config in configs:
        rows, gap_row = run_config(config, table, genus_codes, folds, lidar, composites_directory)
        all_rows += rows
        gap_rows.append(gap_row)
        # Save as we go, so a long run can be inspected or resumed.
        pd.DataFrame(all_rows).to_csv(output_directory / "temporal_experiments.csv", index=False)
        pd.DataFrame(gap_rows).to_csv(output_directory / "gap_summary.csv", index=False)

    results, gaps = pd.DataFrame(all_rows), pd.DataFrame(gap_rows)
    gap_columns = ["config", "periods_per_year", "share_trees_with_gaps", "4b_share_values_empty", "8b_share_values_empty"]
    write_report(output_directory, results, gaps[gap_columns], len(table), arguments.tile_size_m)
    print(f"Wrote {output_directory / 'temporal_experiments_report.md'}")


if __name__ == "__main__":
    main()
