"""Per-year features: drop 2018? Interpolate gaps or leave them missing?

2018 single-year composites are the sparsest (28% of 4-band values empty
at 14-day periods, vs 1-10% in later years), and gaps are filled by circular
interpolation. This script scores per-year 14-day features + LiDAR for:
  2018-2025 or 2019-2025, each with gaps interpolated or left NaN (XGBoost
  handles missing values natively; z-scores ignore empty periods).
The 2018-2025 interpolated run is identical to run_year_pooling_experiments.py's
per-year 14-day run (same crowns, folds and model).

Outputs (in --output): gap_and_year_variants.csv, gap_and_year_variants_per_genus.csv
and gap_and_year_variants_report.md.

Usage:
    uv run python scripts/run_gap_and_year_variants.py --scratch /path/on/local/disk
"""

import argparse
import pathlib
import time

import pandas as pd

from urban_tree_classification import genus_model, temporal_features, training_table
from urban_tree_classification.reporting import markdown_table

DEFAULT_LABELS = "/mnt/e/Philadelphia/LiDAR/outputs/philadelphia_crown_labels.parquet"
DEFAULT_METRICS = "/mnt/e/Philadelphia/LiDAR/outputs/philadelphia_crown_metrics.parquet"
DEFAULT_POLYGONS = "/mnt/e/Philadelphia/LiDAR/uvm_polygons_philadelphia_2022.gpkg"
DEFAULT_PLANETSCOPE = "/mnt/e/Philadelphia/LiDAR/outputs/classification/planetscope/planetscope_features.parquet"
DEFAULT_COMPOSITES = "/mnt/e/Philadelphia/LiDAR/outputs/classification/temporal_composites"
DEFAULT_OUTPUT = "/mnt/e/Philadelphia/LiDAR/outputs/classification/gap_and_year_variants"

PERIOD = 14
VARIANTS = {
    (first, fill): temporal_features.Block("per-year", PERIOD, first, 2025, fill_gaps=fill)
    for first in (2018, 2019)
    for fill in (True, False)
}


def parse_arguments():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--labels", default=DEFAULT_LABELS)
    parser.add_argument("--metrics", default=DEFAULT_METRICS)
    parser.add_argument("--polygons", default=DEFAULT_POLYGONS)
    parser.add_argument("--planetscope", default=DEFAULT_PLANETSCOPE, help="Main feature table (for the NDVI filter).")
    parser.add_argument("--composites", default=DEFAULT_COMPOSITES)
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    parser.add_argument("--scratch", default=None, help="Directory for the temporary feature matrix (default: --output).")
    parser.add_argument("--tile-size-m", type=float, default=genus_model.DEFAULT_TILE_SIZE_M)
    return parser.parse_args()


def main():
    arguments = parse_arguments()
    output_directory = pathlib.Path(arguments.output)
    output_directory.mkdir(parents=True, exist_ok=True)
    scratch = pathlib.Path(arguments.scratch) if arguments.scratch else output_directory
    scratch.mkdir(parents=True, exist_ok=True)

    table, genera, _ = training_table.build_training_table(
        arguments.labels, arguments.metrics, arguments.polygons, arguments.planetscope, planetscope_columns=[]
    )
    genus_codes = pd.Categorical(table.genus, categories=genera).codes.astype(int)
    folds = genus_model.tile_folds(genus_codes, genus_model.grid_tiles(table.x_m, table.y_m, arguments.tile_size_m))
    lidar = table[training_table.LIDAR_FEATURES].to_numpy("float32")

    rows, genus_rows = [], []
    feature_file = scratch / "gap_variants_features_temporary.npy"
    for (first_year, fill), block in VARIANTS.items():
        started = time.time()
        features, _ = temporal_features.write_feature_matrix(
            feature_file, [block], pathlib.Path(arguments.composites), table.tree_id.to_numpy(), leading=lidar
        )
        predicted = genus_model.cross_validated_predictions(features, genus_codes, folds)
        description = {
            "years": f"{first_year}-2025",
            "gaps": "interpolated" if fill else "left missing",
            "feature_count": features.shape[1],
        }
        del features
        feature_file.unlink()
        rows.append({**description, **genus_model.scores(genus_codes, predicted)})
        per_genus = genus_model.per_genus_scores(genus_codes, predicted, genera)
        genus_rows += [{**description, **row} for row in per_genus.to_dict("records")]
        print(
            f"  {description['years']} {description['gaps']:13s} OA {rows[-1]['overall_accuracy']:.3f} "
            f"BA {rows[-1]['balanced_accuracy']:.3f} ({(time.time() - started) / 60:.1f} min)",
            flush=True,
        )
        pd.DataFrame(rows).to_csv(output_directory / "gap_and_year_variants.csv", index=False)
        pd.DataFrame(genus_rows).to_csv(output_directory / "gap_and_year_variants_per_genus.csv", index=False)

    per_genus = pd.DataFrame(genus_rows)
    per_genus["variant"] = per_genus.years + ", " + per_genus.gaps
    genus_f1 = per_genus.pivot_table(index="genus", columns="variant", values="f1").reindex(genera).reset_index()
    lines = [
        "# Per-year 14-day features: dropping 2018, and gap handling",
        "",
        f"{len(table)} crowns, {len(genera)} genera; PlanetScope per-year 14-day + LiDAR; XGBoost, balanced class "
        f"weights; 5 folds grouped by {arguments.tile_size_m:g} m tiles.",
        "",
        markdown_table(pd.DataFrame(rows)),
        "",
        "## Per-genus F1",
        "",
        markdown_table(genus_f1),
        "",
    ]
    (output_directory / "gap_and_year_variants_report.md").write_text("\n".join(lines))
    print(f"Wrote {output_directory / 'gap_and_year_variants_report.md'}")


if __name__ == "__main__":
    main()
