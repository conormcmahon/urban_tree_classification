"""Which years and seasons drive per-year gains, by genus?

Per-year features (one 14-day composite series per year, 2018-2025) beat
pooled features, most for Zelkova and Fraxinus. Two explanations are
possible: genus-specific one-year phenology anomalies, or trees being
planted or establishing during the window (young trees look different in
early years). This script provides three views:

1. Permutation importance: for each fold's test crowns, shuffle one group of
   features (one year, one 14-day period across all years, or the LiDAR
   metrics) together across crowns, predict again, and measure the drop in
   each genus's F1 (out-of-fold, all folds pooled). A large drop means the
   model relies on that group for that genus.
2. Per-genus gain: XGBoost multiclass models grow one tree per genus per
   round, so summing split gain over that genus's trees, by feature group,
   shows what the model uses to recognize each genus.
3. Establishment check: median summer NDVI by genus and year, and the share
   of small stems (DBH <= 15 cm). Steadily rising NDVI suggests young,
   growing trees.

Crowns, folds and model are those of run_year_pooling_experiments.py.

Outputs (in --output): permutation_by_year.csv, permutation_by_period.csv,
gain_by_year.csv, gain_by_period.csv, summer_ndvi_by_genus.csv and
explain_per_year_gains_report.md.

Usage:
    uv run python scripts/explain_per_year_gains.py
"""

import argparse
import pathlib
import re
import time

import numpy as np
import pandas as pd
import sklearn.metrics

from urban_tree_classification import genus_model, temporal_features, training_table
from urban_tree_classification.reporting import markdown_table

DEFAULT_LABELS = "/mnt/e/Philadelphia/LiDAR/outputs/philadelphia_crown_labels.parquet"
DEFAULT_METRICS = "/mnt/e/Philadelphia/LiDAR/outputs/philadelphia_crown_metrics.parquet"
DEFAULT_POLYGONS = "/mnt/e/Philadelphia/LiDAR/uvm_polygons_philadelphia_2022.gpkg"
DEFAULT_PLANETSCOPE = "/mnt/e/Philadelphia/LiDAR/outputs/classification/planetscope/planetscope_features.parquet"
DEFAULT_COMPOSITES = "/mnt/e/Philadelphia/LiDAR/outputs/classification/temporal_composites"
DEFAULT_OUTPUT = "/mnt/e/Philadelphia/LiDAR/outputs/classification/per_year_explanation"

BLOCK = temporal_features.Block("per-year", 14, 2018, 2025)
PERIOD_DAYS = 14
SMALL_DBH_CM = 15.0
FOCUS_GENERA = ("Zelkova", "Fraxinus")


def parse_arguments():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--labels", default=DEFAULT_LABELS)
    parser.add_argument("--metrics", default=DEFAULT_METRICS)
    parser.add_argument("--polygons", default=DEFAULT_POLYGONS)
    parser.add_argument("--planetscope", default=DEFAULT_PLANETSCOPE, help="Main feature table (NDVI filter, summer NDVI).")
    parser.add_argument("--composites", default=DEFAULT_COMPOSITES)
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    parser.add_argument("--tile-size-m", type=float, default=genus_model.DEFAULT_TILE_SIZE_M)
    parser.add_argument(
        "--scratch",
        default=None,
        help="Directory for the temporary on-disk feature matrix (default: --output). Local disk is faster.",
    )
    return parser.parse_args()


def feature_groups(names):
    """Column indices per year, per period (all years) and for LiDAR."""
    years, periods, lidar = {}, {}, []
    for index, name in enumerate(names):
        match = re.match(r"^\d+b_(\d{4})_z_.*_p(\d+)$", name)
        if match is None:
            lidar.append(index)
            continue
        years.setdefault(int(match.group(1)), []).append(index)
        periods.setdefault(int(match.group(2)), []).append(index)
    return years, periods, lidar


def period_label(number):
    """Approximate calendar dates of a 14-day period (non-leap year)."""
    start = pd.Timestamp("2025-01-01") + pd.Timedelta(days=(number - 1) * PERIOD_DAYS)
    return f"p{number:02d} ({start:%b %d})"


def per_genus_f1(genus_codes, predicted, genus_count):
    return sklearn.metrics.f1_score(genus_codes, predicted, labels=range(genus_count), average=None, zero_division=0)


def class_gain(model, genus_count, feature_count):
    """Total split gain per (genus, feature) from the genus's own trees."""
    trees = model.get_booster().trees_to_dataframe()
    splits = trees[trees.Feature != "Leaf"].copy()
    splits["genus"] = splits.Tree % genus_count
    splits["feature"] = splits.Feature.str.slice(1).astype(int)  # Names are f0, f1, ...
    gain = np.zeros((genus_count, feature_count))
    summed = splits.groupby(["genus", "feature"]).Gain.sum()
    gain[summed.index.get_level_values(0), summed.index.get_level_values(1)] = summed.to_numpy()
    return gain


def main():
    arguments = parse_arguments()
    output_directory = pathlib.Path(arguments.output)
    output_directory.mkdir(parents=True, exist_ok=True)
    scratch = pathlib.Path(arguments.scratch) if arguments.scratch else output_directory
    scratch.mkdir(parents=True, exist_ok=True)

    ndvi_columns = [f"{training_table.SUMMER_NDVI_PREFIX}{year}" for year in range(2018, 2026)]
    table, genera, _ = training_table.build_training_table(
        arguments.labels, arguments.metrics, arguments.polygons, arguments.planetscope, planetscope_columns=[]
    )
    genus_codes = pd.Categorical(table.genus, categories=genera).codes.astype(int)
    folds = genus_model.tile_folds(genus_codes, genus_model.grid_tiles(table.x_m, table.y_m, arguments.tile_size_m))
    feature_file = scratch / "explain_features_temporary.npy"
    features, names = temporal_features.write_feature_matrix(
        feature_file,
        [BLOCK],
        pathlib.Path(arguments.composites),
        table.tree_id.to_numpy(),
        leading=table[training_table.LIDAR_FEATURES].to_numpy("float32"),
        leading_names=training_table.LIDAR_FEATURES,
    )
    years, periods, lidar = feature_groups(names)
    groups = {f"year {y}": idx for y, idx in sorted(years.items())}
    groups |= {period_label(p): idx for p, idx in sorted(periods.items())}
    groups["LiDAR metrics"] = lidar
    print(f"{len(table)} crowns, {features.shape[1]} features, {len(groups)} permutation groups", flush=True)

    genus_count = len(genera)
    baseline = np.full(len(table), -1)
    permuted = {name: np.full(len(table), -1) for name in groups}
    gain = np.zeros((genus_count, features.shape[1]))
    random = np.random.default_rng(genus_model.RANDOM_SEED)
    for fold_number, (train, test) in enumerate(folds, start=1):
        started = time.time()
        model = genus_model.fit_model(features[train], genus_codes[train])
        test_features = np.array(features[test])
        baseline[test] = model.predict(test_features)
        gain += class_gain(model, genus_count, features.shape[1])
        order = random.permutation(len(test))
        for name, columns in groups.items():
            shuffled = test_features.copy()
            # Same row order for every column of the group keeps the group's internal structure.
            shuffled[:, columns] = test_features[np.ix_(order, columns)]
            permuted[name][test] = model.predict(shuffled)
        print(f"  fold {fold_number}/{len(folds)} ({(time.time() - started) / 60:.1f} min)", flush=True)
    del features
    feature_file.unlink()

    baseline_f1 = per_genus_f1(genus_codes, baseline, genus_count)
    drops = pd.DataFrame(
        {name: baseline_f1 - per_genus_f1(genus_codes, predicted, genus_count) for name, predicted in permuted.items()},
        index=pd.Index(genera, name="genus"),
    )
    gain_share = gain / gain.sum(axis=1, keepdims=True)
    gain_groups = pd.DataFrame(
        {name: gain_share[:, columns].sum(axis=1) for name, columns in groups.items()}, index=pd.Index(genera, name="genus")
    )
    year_columns = [c for c in groups if c.startswith("year ")] + ["LiDAR metrics"]
    period_columns = [c for c in groups if c.startswith("p")]
    drops[year_columns].reset_index().to_csv(output_directory / "permutation_by_year.csv", index=False)
    drops[period_columns].reset_index().to_csv(output_directory / "permutation_by_period.csv", index=False)
    gain_groups[year_columns].reset_index().to_csv(output_directory / "gain_by_year.csv", index=False)
    gain_groups[period_columns].reset_index().to_csv(output_directory / "gain_by_period.csv", index=False)

    # Establishment check.
    ndvi = pd.read_parquet(arguments.planetscope, columns=ndvi_columns).reindex(table.tree_id.to_numpy())
    ndvi.index = table.index
    by_genus = ndvi.groupby(table.genus).median()
    by_genus.columns = [c.removeprefix(training_table.SUMMER_NDVI_PREFIX) for c in by_genus.columns]
    by_genus["rise 2018-2025"] = by_genus["2025"] - by_genus["2018"]
    by_genus[f"share DBH <= {SMALL_DBH_CM:g} cm"] = (table.dbh_cm <= SMALL_DBH_CM).groupby(table.genus).mean()
    by_genus = by_genus.reindex(genera)
    by_genus.reset_index().to_csv(output_directory / "summer_ndvi_by_genus.csv", index=False)

    top_periods = {
        genus: ", ".join(f"{p} ({drops.loc[genus, p]:.3f})" for p in drops.loc[genus, period_columns].nlargest(4).index)
        for genus in genera
    }
    lines = [
        "# Which years and seasons drive per-year gains?",
        "",
        f"Per-year 14-day features 2018-2025 + LiDAR, XGBoost, 5 folds grouped by {arguments.tile_size_m:g} m tiles; "
        f"{len(table)} crowns. Out-of-fold macro F1 {per_genus_f1(genus_codes, baseline, genus_count).mean():.3f}.",
        "",
        "## Permutation importance by year (drop in F1 when that year's features are shuffled)",
        "",
        "Years are correlated, so a year's drop understates its information: other years can stand in for it.",
        "",
        markdown_table(drops[year_columns].reset_index()),
        "",
        "## Periods (all years) with the largest F1 drop, by genus",
        "",
        markdown_table(pd.DataFrame({"genus": genera, "largest drops": [top_periods[g] for g in genera]})),
        "",
        "## Share of each genus's split gain, by year",
        "",
        markdown_table(gain_groups[year_columns].reset_index()),
        "",
        "## Establishment check: median summer NDVI by year, and share of small stems",
        "",
        markdown_table(by_genus.reset_index()),
        "",
        f"Focus genera: {', '.join(FOCUS_GENERA)}. Full per-period tables in the CSVs.",
        "",
    ]
    (output_directory / "explain_per_year_gains_report.md").write_text("\n".join(lines))
    print(f"Wrote {output_directory / 'explain_per_year_gains_report.md'}")


if __name__ == "__main__":
    main()
