"""How much do validation design and class weighting change the scores?

Scores the same crowns and features as run_genus_classifier.py under:
  tile-grouped 5-fold CV (our default: no square spatial tile in both training and test);
  random stratified 5-fold CV (neighbouring trees can be split between them);
  a single random 80/20 split (Miller et al.).
Each is run with balanced class weights (ours) and unweighted (Miller), for
LiDAR only, PlanetScope only and PlanetScope + LiDAR.

Street trees of one genus are often planted together, so random splits
put near-identical neighbours in both training and test, which is expected
to inflate scores relative to the spatially grouped design.

Inputs: as run_genus_classifier.py. Outputs (in --output):
validation_design.csv and validation_design_report.md.

Usage:
    uv run python scripts/run_validation_design.py
"""

import argparse
import pathlib
import time
import warnings

import pandas as pd
import pyarrow.parquet as pq

from urban_tree_classification import genus_model, training_table
from urban_tree_classification.reporting import markdown_table

DEFAULT_LABELS = "/mnt/e/Philadelphia/LiDAR/outputs/philadelphia_crown_labels.parquet"
DEFAULT_METRICS = "/mnt/e/Philadelphia/LiDAR/outputs/philadelphia_crown_metrics.parquet"
DEFAULT_POLYGONS = "/mnt/e/Philadelphia/LiDAR/uvm_polygons_philadelphia_2022.gpkg"
DEFAULT_PLANETSCOPE = "/mnt/e/Philadelphia/LiDAR/outputs/classification/planetscope/planetscope_features.parquet"
DEFAULT_OUTPUT = "/mnt/e/Philadelphia/LiDAR/outputs/classification/validation_design"


def parse_arguments():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--labels", default=DEFAULT_LABELS)
    parser.add_argument("--metrics", default=DEFAULT_METRICS)
    parser.add_argument("--polygons", default=DEFAULT_POLYGONS)
    parser.add_argument("--planetscope", default=DEFAULT_PLANETSCOPE)
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--tile-size-m",
        type=float,
        default=genus_model.DEFAULT_TILE_SIZE_M,
        help="Side of the square spatial tiles that group cross-validation folds (default: %(default)s m).",
    )
    return parser.parse_args()


def main():
    arguments = parse_arguments()
    output_directory = pathlib.Path(arguments.output)
    output_directory.mkdir(parents=True, exist_ok=True)
    warnings.filterwarnings("ignore", message="y_pred contains classes not in y_true")

    names = pq.read_schema(arguments.planetscope).names
    planetscope_columns = [n for n in names if n.startswith("4b_z_") or n.startswith("8b_z_")]
    table, genera, _ = training_table.build_training_table(
        arguments.labels, arguments.metrics, arguments.polygons, arguments.planetscope, planetscope_columns
    )
    genus_codes = pd.Categorical(table.genus, categories=genera).codes.astype(int)
    table["cv_tile"] = genus_model.grid_tiles(table.x_m, table.y_m, arguments.tile_size_m)

    designs = {
        f"{arguments.tile_size_m:g} m tile-grouped 5-fold": genus_model.tile_folds(genus_codes, table.cv_tile.to_numpy()),
        "random 5-fold": genus_model.random_folds(genus_codes),
        "random 80/20 holdout (Miller)": genus_model.random_holdout(len(table)),
    }
    feature_sets = {
        "LiDAR only": training_table.LIDAR_FEATURES,
        "PlanetScope 4b + 8b": planetscope_columns,
        "PlanetScope + LiDAR": planetscope_columns + training_table.LIDAR_FEATURES,
    }
    weightings = {"balanced": "balanced", "unweighted (Miller)": None}

    rows = []
    for feature_name, columns in feature_sets.items():
        features = table[columns].to_numpy("float32")
        for design_name, folds in designs.items():
            for weighting_name, class_weight in weightings.items():
                started = time.time()
                predicted = genus_model.cross_validated_predictions(features, genus_codes, folds, class_weight=class_weight)
                scored = predicted >= 0  # The holdout scores only its 20% test crowns.
                rows.append(
                    {
                        "feature_set": feature_name,
                        "validation": design_name,
                        "class_weights": weighting_name,
                        **genus_model.scores(genus_codes[scored], predicted[scored]),
                    }
                )
                print(
                    f"  {feature_name:22s} {design_name:30s} {weighting_name:20s} "
                    f"OA {rows[-1]['overall_accuracy']:.3f} BA {rows[-1]['balanced_accuracy']:.3f} ({time.time() - started:.0f} s)",
                    flush=True,
                )
                pd.DataFrame(rows).to_csv(output_directory / "validation_design.csv", index=False)

    results = pd.DataFrame(rows)
    lines = [
        "# Validation design and class weighting",
        "",
        f"{len(table)} crowns, {len(genera)} genera (chance balanced accuracy {1 / len(genera):.3f}). "
        "Monthly z-scored PlanetScope features (4b 2018-2025, 8b 2021-2025) and 35 LiDAR crown metrics.",
        "",
        markdown_table(results),
        "",
    ]
    (output_directory / "validation_design_report.md").write_text("\n".join(lines))
    print(f"Wrote {output_directory / 'validation_design_report.md'}")


if __name__ == "__main__":
    main()
