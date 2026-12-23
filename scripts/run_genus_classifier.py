"""Miller-style genus classifier for Philadelphia: PlanetScope + LiDAR crown metrics.

Trains and cross-validates (5 folds grouped by square spatial tiles) a gradient
boosting genus classifier on labeled crowns of the common genera, and runs
first sensitivity tests on tree size.

1. Feature sets: LiDAR crown metrics only, PlanetScope only (4-band,
   8-band, both), and PlanetScope + LiDAR. PlanetScope features (--design):
     per-year-14 (default): z-scored 14-day composites and band-pair
         indices kept separate for each year, 4b 2018-2025 and 8b 2021-2025
         (from build_temporal_composites.py; gaps interpolated);
     pooled-monthly: Miller-style monthly composites pooled over all years
         (from build_planetscope_features.py).
2. Accuracy by stem diameter (DBH), crown diameter and match type, from the
   PlanetScope + LiDAR out-of-fold predictions.
3. Size filters. DBH is known for every training crown (all have a stem)
   but not at prediction time for unlabeled crowns, so it can only filter
   training data; crown diameter (from the polygon) can filter both.
   Each training filter is compared with a size-matched random subset, to
   separate the effect of which crowns are removed from how many.

Inputs: crown labels, LiDAR crown metrics, crown polygons, the PlanetScope
feature table from build_planetscope_features.py (always needed, for the
summer NDVI filter) and, for per-year features, the composites directory.
Outputs (in --output): CSV tables, out-of-fold predictions and a markdown
report, genus_classifier_report.md.

Usage:
    uv run python scripts/run_genus_classifier.py
"""

import argparse
import pathlib
import time
import warnings

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from urban_tree_classification.reporting import markdown_table
from urban_tree_classification import genus_model, temporal_features, training_table

DEFAULT_LABELS = "/mnt/e/Philadelphia/LiDAR/outputs/philadelphia_crown_labels.parquet"
DEFAULT_METRICS = "/mnt/e/Philadelphia/LiDAR/outputs/philadelphia_crown_metrics.parquet"
DEFAULT_POLYGONS = "/mnt/e/Philadelphia/LiDAR/uvm_polygons_philadelphia_2022.gpkg"
DEFAULT_PLANETSCOPE = "/mnt/e/Philadelphia/LiDAR/outputs/classification/planetscope/planetscope_features.parquet"
DEFAULT_COMPOSITES = "/mnt/e/Philadelphia/LiDAR/outputs/classification/temporal_composites"
DEFAULT_OUTPUT = "/mnt/e/Philadelphia/LiDAR/outputs/classification/genus_classifier"

DESIGNS = {
    "per-year-14": "per-year 14-day composites (4b 2018-2025, 8b 2021-2025), z-scored within each year, gaps interpolated",
    "pooled-monthly": "monthly composites pooled over all years (4b 2018-2025, 8b 2021-2025)",
}
DEFAULT_DESIGN = "per-year-14"
PER_YEAR_PERIOD = 14
PER_YEAR_WINDOW = (2018, 2025)

# Miller's minimum stem diameter for training trees: DBH > 4 in.
MILLER_MINIMUM_DBH_CM = 4 * 2.54
DBH_BINS_CM = [0, MILLER_MINIMUM_DBH_CM, 20, 30, 45, 60, np.inf]
CROWN_DIAMETER_BINS_M = [0, 3, 6, 9, 12, np.inf]  # PlanetScope pixels are 3 m.
CROWN_DIAMETER_FILTERS_M = (3, 6)

COMBINED_FEATURE_SET = "PlanetScope + LiDAR"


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
    parser.add_argument("--design", choices=DESIGNS, default=DEFAULT_DESIGN, help="PlanetScope features (default: %(default)s).")
    parser.add_argument("--composites", default=DEFAULT_COMPOSITES)
    parser.add_argument("--scratch", default=None, help="Directory for temporary feature matrices (default: --output).")
    parser.add_argument("--skip-size-filters", action="store_true", help="Skip the training-filter tests (step 3).")
    return parser.parse_args()


def planetscope_feature_sets(planetscope_path):
    """Z-scored PlanetScope feature columns: 4-band, 8-band."""
    names = pq.read_schema(planetscope_path).names
    return {
        "4b": [name for name in names if name.startswith("4b_z_")],
        "8b": [name for name in names if name.startswith("8b_z_")],
    }


def feature_builders(design, table, planetscope_path, composites_directory, scratch):
    """Feature set name -> function returning that set's matrix (crowns x features).

    Per-year matrices are written to an on-disk file in scratch and returned
    memory-mapped; each call overwrites the previous one, so use one at a time.
    """
    lidar = table[training_table.LIDAR_FEATURES].to_numpy("float32")
    if design == "pooled-monthly":
        sets = planetscope_feature_sets(planetscope_path)

        def columns(names, with_lidar):
            return lambda: np.concatenate([table[names].to_numpy("float32")] + ([lidar] if with_lidar else []), axis=1)

        four, eight = sets["4b"], sets["8b"]
    else:
        path = scratch / "genus_classifier_features_temporary.npy"

        def columns(set_names, with_lidar):
            block = temporal_features.Block("per-year", PER_YEAR_PERIOD, *PER_YEAR_WINDOW, sets=set_names)
            return lambda: temporal_features.write_feature_matrix(
                path, [block], composites_directory, table.tree_id.to_numpy(), leading=lidar if with_lidar else None
            )[0]

        four, eight = ("4b",), ("8b",)
    combine = (lambda a, b: a + b) if design == "pooled-monthly" else (lambda a, b: (*a, *b))
    return {
        "LiDAR only": lambda: lidar,
        "PlanetScope 4b only": columns(four, False),
        "PlanetScope 8b only": columns(eight, False),
        "PlanetScope 4b + 8b": columns(combine(four, eight), False),
        COMBINED_FEATURE_SET: columns(combine(four, eight), True),
    }


def run_feature_sets(genus_codes, folds, builders):
    """Out-of-fold predictions and scores for each feature set."""
    predictions, rows = {}, []
    for name, build in builders.items():
        started = time.time()
        features = build()
        predicted = genus_model.cross_validated_predictions(features, genus_codes, folds)
        predictions[name] = predicted
        rows.append({"feature_set": name, "features": features.shape[1], **genus_model.scores(genus_codes, predicted)})
        del features
        print(f"  {name:28s} balanced accuracy {rows[-1]['balanced_accuracy']:.3f} ({time.time() - started:.0f} s)", flush=True)
    return predictions, pd.DataFrame(rows)


def scores_by_group(genus_codes, predicted, groups, group_name):
    """Scores within each group (e.g. a size bin)."""
    rows = []
    for group in groups.cat.categories if hasattr(groups, "cat") else sorted(groups.unique()):
        inside = (groups == group).to_numpy()
        if inside.sum() == 0:
            continue
        rows.append({group_name: str(group), **genus_model.scores(genus_codes[inside], predicted[inside])})
    return pd.DataFrame(rows)


def run_size_filters(table, genus_codes, folds, features, baseline_predicted):
    """Training filters (with size-matched controls) crossed with prediction filters."""
    crown_diameter = table.crown_diameter_m.to_numpy()
    training_filters = {"None (all crowns)": None, f"DBH > {MILLER_MINIMUM_DBH_CM:.2f} cm (Miller)": table.dbh_cm.to_numpy() > MILLER_MINIMUM_DBH_CM}
    for minimum in CROWN_DIAMETER_FILTERS_M:
        training_filters[f"Crown diameter >= {minimum} m"] = crown_diameter >= minimum
    prediction_filters = {"All crowns": np.ones(len(table), bool)}
    for minimum in CROWN_DIAMETER_FILTERS_M:
        prediction_filters[f"Crown diameter >= {minimum} m"] = crown_diameter >= minimum

    rows = []
    for training_name, mask in training_filters.items():
        variants = [("filter", baseline_predicted)] if mask is None else []
        if mask is not None:
            started = time.time()
            variants.append(("filter", genus_model.cross_validated_predictions(features, genus_codes, folds, train_mask=mask)))
            variants.append(
                ("size-matched random", genus_model.cross_validated_predictions(features, genus_codes, folds, size_matched_to=mask))
            )
            print(f"  training filter {training_name}: {time.time() - started:.0f} s", flush=True)
        for variant, predicted in variants:
            for prediction_name, keep in prediction_filters.items():
                rows.append(
                    {
                        "training_filter": training_name,
                        "training_variant": variant,
                        "training_share_kept": 1.0 if mask is None else mask.mean(),
                        "evaluated_on": prediction_name,
                        **genus_model.scores(genus_codes[keep], predicted[keep]),
                    }
                )
    return pd.DataFrame(rows)



def write_report(
    output_directory, genera, funnel, set_scores, per_genus, by_dbh, by_crown, by_match, size_filters, tile_size_m, design
):
    chance = 1 / len(genera)
    lines = [
        "# Genus classifier: PlanetScope + LiDAR (Philadelphia, first pass)",
        "",
        f"Genera ({len(genera)}, covering 85% of labeled crowns): {', '.join(genera)}. Chance balanced accuracy {chance:.3f}.",
        f"Model: XGBoost, balanced class weights; 5-fold cross-validation grouped by {tile_size_m:g} m spatial tiles.",
        f"PlanetScope features ({design}): {DESIGNS[design]}; bands and band-pair normalized differences, z-scored per tree; "
        "sampled at the labeling stem; daily mean aggregation; per-band acceptance filter.",
        "",
        "## Crowns used",
        "",
        markdown_table(funnel, float_format="{:.0f}"),
        "",
        "## Feature sets",
        "",
        markdown_table(set_scores),
        "",
        f"## Per genus ({COMBINED_FEATURE_SET})",
        "",
        markdown_table(per_genus),
        "",
        f"## Accuracy by stem diameter ({COMBINED_FEATURE_SET}, out-of-fold)",
        "",
        markdown_table(by_dbh),
        "",
        f"## Accuracy by crown diameter ({COMBINED_FEATURE_SET}, out-of-fold)",
        "",
        markdown_table(by_crown),
        "",
        f"## Accuracy by match type ({COMBINED_FEATURE_SET}, out-of-fold)",
        "",
        markdown_table(by_match),
        "",
    ]
    if size_filters is not None:
        lines += [
            f"## Size filters ({COMBINED_FEATURE_SET})",
            "",
            "Rows: which crowns the model was trained on (the filter, or a random subset of the same size). "
            "Column 'evaluated_on': which test crowns were scored (a crown-diameter filter can be applied at prediction time; "
            "DBH cannot, since unlabeled crowns have no measured stem).",
            "",
            markdown_table(size_filters),
            "",
        ]
    (output_directory / "genus_classifier_report.md").write_text("\n".join(lines))


def main():
    arguments = parse_arguments()
    output_directory = pathlib.Path(arguments.output)
    output_directory.mkdir(parents=True, exist_ok=True)
    warnings.filterwarnings("ignore", message="y_pred contains classes not in y_true")

    scratch = pathlib.Path(arguments.scratch) if arguments.scratch else output_directory
    scratch.mkdir(parents=True, exist_ok=True)
    # Pooled features come from the main table (rows missing any are dropped);
    # per-year features are built from the composites below.
    planetscope_columns = []
    if arguments.design == "pooled-monthly":
        planetscope_sets = planetscope_feature_sets(arguments.planetscope)
        planetscope_columns = planetscope_sets["4b"] + planetscope_sets["8b"]
    table, genera, funnel = training_table.build_training_table(
        arguments.labels, arguments.metrics, arguments.polygons, arguments.planetscope, planetscope_columns
    )
    print(funnel.to_string(index=False))
    genus_codes = pd.Categorical(table.genus, categories=genera).codes.astype(int)
    table["cv_tile"] = genus_model.grid_tiles(table.x_m, table.y_m, arguments.tile_size_m)
    folds = genus_model.tile_folds(genus_codes, table.cv_tile.to_numpy())

    builders = feature_builders(arguments.design, table, arguments.planetscope, pathlib.Path(arguments.composites), scratch)
    print(f"Feature sets ({arguments.design}):")
    predictions, set_scores = run_feature_sets(genus_codes, folds, builders)
    combined = predictions[COMBINED_FEATURE_SET]

    out_of_fold = table[["polygon_id", "tree_id", "tile", "cv_tile", "genus", "match_type", "dbh_cm", "crown_diameter_m"]].copy()
    for name, predicted in predictions.items():
        out_of_fold[f"predicted: {name}"] = np.asarray(genera)[predicted]
    out_of_fold.to_parquet(output_directory / "out_of_fold_predictions.parquet")

    per_genus = genus_model.per_genus_scores(genus_codes, combined, genera)
    by_dbh = scores_by_group(genus_codes, combined, pd.cut(table.dbh_cm, DBH_BINS_CM, right=True), "dbh_cm")
    by_crown = scores_by_group(genus_codes, combined, pd.cut(table.crown_diameter_m, CROWN_DIAMETER_BINS_M, right=False), "crown_diameter_m")
    by_match = scores_by_group(genus_codes, combined, table.match_type, "match_type")

    size_filters = None
    if not arguments.skip_size_filters:
        print("Size filters:")
        features = builders[COMBINED_FEATURE_SET]()
        size_filters = run_size_filters(table, genus_codes, folds, features, combined)
        del features
    (scratch / "genus_classifier_features_temporary.npy").unlink(missing_ok=True)

    for name, frame in {
        "funnel": funnel,
        "feature_set_scores": set_scores,
        "per_genus": per_genus,
        "scores_by_dbh": by_dbh,
        "scores_by_crown_diameter": by_crown,
        "scores_by_match_type": by_match,
        "size_filters": size_filters,
    }.items():
        if frame is not None:
            frame.to_csv(output_directory / f"{name}.csv", index=False)
    write_report(
        output_directory, genera, funnel, set_scores, per_genus, by_dbh, by_crown, by_match, size_filters, arguments.tile_size_m, arguments.design
    )
    print(f"Wrote {output_directory / 'genus_classifier_report.md'}")


if __name__ == "__main__":
    main()
