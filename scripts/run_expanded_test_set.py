r"""Accuracy on an expanded test set with fewer restrictions (after Miller et al. 2026).

Miller et al. scored their classifier twice: on held-out "high-quality"
trees (the training restrictions) and on an expanded test set of single
stems > 3 m tall with summer NDVI > 0.3 every year, of any genus and
condition. Trees of genera the model does not predict are always wrong, so
the expanded set lowers user's accuracy (precision) most.

Here, with the default design (per-year 14-day PlanetScope + LiDAR):
1. The high-quality crowns (common genera, NDVI filter; as in
   run_genus_classifier.py) are split into the same 5 tile-grouped folds,
   and one model is trained per fold on the other folds' high-quality crowns.
2. Every labeled crown outside the high-quality set (other genera, failing
   the NDVI filter) is predicted by the model of the fold that holds its
   tile, so no crown is predicted by a model trained on its own tile.
   Crowns in tiles with no high-quality crown get a fold from a hash of the
   tile. Unlike Miller's 80/20 split, every high-quality crown is predicted
   once, so no reweighting of the high-quality part is needed.
3. Scores for:
     high quality (the main run's crowns);
     Miller-like expanded: high quality + other genera, NDVI filter, > 3 m tall;
     expanded with NDVI failures: all labeled crowns > 3 m tall.
   Balanced accuracy is the mean recall of the modelled genera; precision
   (user's accuracy) counts predictions on crowns of every genus.
   Also: what crowns of other genera are predicted as, and how a
   confidence threshold trades coverage for accuracy.

Inputs: crown labels, LiDAR crown metrics, crown polygons, the PlanetScope
feature table (summer NDVI), and single-year 14-day composites for every
labeled stem (build_temporal_composites.py --stems labeled).
Outputs (in --output): predictions.parquet (predicted genus and class
probabilities per crown), CSV tables and expanded_test_set_report.md.

Usage:
    uv run python scripts/run_expanded_test_set.py --scratch /path/to/local/scratch
"""

import argparse
import pathlib
import time
import warnings
import zlib

import numpy as np
import pandas as pd
import sklearn.metrics

from urban_tree_classification import genus_model, temporal_features, training_table
from urban_tree_classification.reporting import markdown_table

DEFAULT_LABELS = "/mnt/e/Philadelphia/LiDAR/outputs/philadelphia_crown_labels.parquet"
DEFAULT_METRICS = "/mnt/e/Philadelphia/LiDAR/outputs/philadelphia_crown_metrics.parquet"
DEFAULT_POLYGONS = "/mnt/e/Philadelphia/LiDAR/uvm_polygons_philadelphia_2022.gpkg"
DEFAULT_PLANETSCOPE = "/mnt/e/Philadelphia/LiDAR/outputs/classification/planetscope/planetscope_features.parquet"
DEFAULT_COMPOSITES = "/mnt/e/Philadelphia/LiDAR/outputs/classification/temporal_composites_all_labeled"
DEFAULT_OUTPUT = "/mnt/e/Philadelphia/LiDAR/outputs/classification/expanded_test_set"
# Out-of-fold predictions of run_genus_classifier.py, to check the high-quality part matches.
DEFAULT_MAIN_RUN = "/mnt/e/Philadelphia/LiDAR/outputs/classification/genus_classifier_xgboost/out_of_fold_predictions.parquet"
MAIN_RUN_COLUMN = "predicted: PlanetScope + LiDAR"

# Default design of run_genus_classifier.py.
PER_YEAR_BLOCK = temporal_features.Block("per-year", 14, 2018, 2025)

# Miller's expanded set: trees > 10 ft (3.048 m) tall.
MINIMUM_HEIGHT_M = 10 * 0.3048
CONFIDENCE_THRESHOLDS = (0.0, 0.5, 0.7, 0.9)
OTHER_GENERA_SHOWN = 20


def parse_arguments():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--labels", default=DEFAULT_LABELS)
    parser.add_argument("--metrics", default=DEFAULT_METRICS)
    parser.add_argument("--polygons", default=DEFAULT_POLYGONS)
    parser.add_argument("--planetscope", default=DEFAULT_PLANETSCOPE)
    parser.add_argument("--composites", default=DEFAULT_COMPOSITES)
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    parser.add_argument("--tile-size-m", type=float, default=genus_model.DEFAULT_TILE_SIZE_M)
    parser.add_argument("--scratch", default=None, help="Directory for the temporary feature matrix (default: --output).")
    parser.add_argument("--main-run", default=DEFAULT_MAIN_RUN, help="run_genus_classifier.py out-of-fold predictions, for a consistency check.")
    parser.add_argument("--rounds", type=int, default=None, help="Override the number of trees (for quick tests only).")
    return parser.parse_args()


def assign_folds(tiles, high_quality, high_quality_folds):
    """Fold number of every crown: high-quality crowns by their test fold, others by their tile's fold."""
    fold = np.full(len(tiles), -1)
    high_quality_index = np.flatnonzero(high_quality)
    tile_fold = {}
    for number, (_, test) in enumerate(high_quality_folds):
        fold[high_quality_index[test]] = number
        tile_fold.update(dict.fromkeys(tiles[high_quality_index[test]], number))
    for row in np.flatnonzero(~high_quality):
        tile = tiles[row]
        # Tiles without high-quality crowns: any fold's model is independent of them.
        fold[row] = tile_fold.get(tile, zlib.crc32(tile.encode()) % len(high_quality_folds))
    return fold


def predict_all(features, genus_codes, high_quality, high_quality_folds, fold, rounds):
    """Class probabilities for every crown from the model of its fold."""
    high_quality_index = np.flatnonzero(high_quality)
    probabilities = np.full((len(fold), genus_codes.max() + 1), np.nan, dtype="float32")
    for number, (train, _) in enumerate(high_quality_folds):
        started = time.time()
        train_rows = high_quality_index[train]
        model = genus_model.fit_model(features[train_rows], genus_codes[train_rows], tree_count=rounds or 300)
        predict_rows = np.flatnonzero(fold == number)
        probabilities[predict_rows] = model.predict_proba(features[predict_rows])
        print(f"  fold {number + 1}: trained on {len(train_rows)}, predicted {len(predict_rows)} ({time.time() - started:.0f} s)", flush=True)
    return probabilities


def set_scores(true_genus, predicted_genus, genera):
    """Scores over crowns of any genus; recall-based scores over the modelled genera only."""
    modelled = np.isin(true_genus, genera)
    recall = [np.mean(predicted_genus[true_genus == g] == g) for g in genera]
    precision = [np.mean(true_genus[predicted_genus == g] == g) if np.any(predicted_genus == g) else np.nan for g in genera]
    f1 = [2 * p * r / (p + r) if p + r > 0 else 0.0 for p, r in zip(precision, recall)]
    return {
        "crowns": len(true_genus),
        "share_in_modelled_genera": modelled.mean(),
        "overall_accuracy": np.mean(true_genus == predicted_genus),
        "overall_accuracy_modelled_genera": np.mean(true_genus[modelled] == predicted_genus[modelled]),
        "kappa": sklearn.metrics.cohen_kappa_score(true_genus, predicted_genus),
        "balanced_accuracy": np.mean(recall),
        "macro_f1": np.mean(f1),
    }, pd.DataFrame({"genus": genera, "recall": recall, "precision": precision, "f1": f1})


def other_genera_predictions(table, genera):
    """For the most common other genera: count, most frequent predicted genus and mean confidence."""
    others = table[~table.in_common_genera]
    rows = []
    for genus, group in others.groupby("genus"):
        counts = group.predicted_genus.value_counts()
        rows.append(
            {
                "genus": genus,
                "crowns": len(group),
                "most_predicted_as": counts.index[0],
                "share_predicted_as_it": counts.iloc[0] / len(group),
                "second": counts.index[1] if len(counts) > 1 else "",
                "mean_confidence": group.confidence.mean(),
            }
        )
    return pd.DataFrame(rows).sort_values("crowns", ascending=False).head(OTHER_GENERA_SHOWN)


def confidence_thresholds(table, genera):
    """Coverage and accuracy when only predictions above a probability threshold are kept."""
    rows = []
    for threshold in CONFIDENCE_THRESHOLDS:
        kept = table[table.confidence >= threshold]
        if kept.empty:
            continue
        scores, _ = set_scores(kept.genus.to_numpy(), kept.predicted_genus.to_numpy(), genera)
        rows.append(
            {
                "minimum_confidence": threshold,
                "share_kept": len(kept) / len(table),
                "share_of_other_genera_kept": (~kept.in_common_genera).sum() / max(1, (~table.in_common_genera).sum()),
                "overall_accuracy": scores["overall_accuracy"],
                "balanced_accuracy": scores["balanced_accuracy"],
            }
        )
    return pd.DataFrame(rows)


def main():
    arguments = parse_arguments()
    output_directory = pathlib.Path(arguments.output)
    output_directory.mkdir(parents=True, exist_ok=True)
    scratch = pathlib.Path(arguments.scratch) if arguments.scratch else output_directory
    scratch.mkdir(parents=True, exist_ok=True)
    warnings.filterwarnings("ignore", message="y_pred contains classes not in y_true")

    table, genera, funnel = training_table.build_training_table(
        arguments.labels, arguments.metrics, arguments.polygons, arguments.planetscope, [], all_genera=True, summer_ndvi_filter=False
    )
    print(funnel.to_string(index=False))
    high_quality = (table.in_common_genera & table.passes_summer_ndvi).to_numpy()
    tall = (table.height_max_m > MINIMUM_HEIGHT_M).to_numpy()
    print(f"{high_quality.sum()} high-quality crowns, {(~high_quality).sum()} others; {tall.mean():.3f} taller than {MINIMUM_HEIGHT_M:.2f} m")

    # Same folds as run_genus_classifier.py: same high-quality crowns, in the same order.
    genus_codes = pd.Categorical(table.genus, categories=genera).codes.astype(int)  # -1 for other genera
    table["cv_tile"] = genus_model.grid_tiles(table.x_m, table.y_m, arguments.tile_size_m)
    tiles = table.cv_tile.to_numpy()
    high_quality_folds = genus_model.tile_folds(genus_codes[high_quality], tiles[high_quality])
    fold = assign_folds(tiles, high_quality, high_quality_folds)

    matrix_path = scratch / "expanded_test_set_features_temporary.npy"
    lidar = table[training_table.LIDAR_FEATURES].to_numpy("float32")
    features, _ = temporal_features.write_feature_matrix(
        matrix_path, [PER_YEAR_BLOCK], pathlib.Path(arguments.composites), table.tree_id.to_numpy(), leading=lidar
    )
    has_missing = np.concatenate(
        [np.isnan(features[start : start + 10000, lidar.shape[1] :]).any(axis=1) for start in range(0, len(table), 10000)]
    )
    print(f"{features.shape[1]} features; {has_missing.sum()} crowns with missing PlanetScope features after gap filling")

    probabilities = predict_all(features, genus_codes, high_quality, high_quality_folds, fold, arguments.rounds)
    del features
    matrix_path.unlink(missing_ok=True)

    table["fold"] = fold
    table["high_quality"] = high_quality
    table["taller_than_3m"] = tall
    table["missing_planetscope_features"] = has_missing
    table["predicted_genus"] = np.asarray(genera)[probabilities.argmax(axis=1)]
    table["confidence"] = probabilities.max(axis=1)
    columns = ["polygon_id", "tree_id", "genus", "match_type", "dbh_cm", "crown_diameter_m", "height_max_m", "cv_tile", "fold",
               "in_common_genera", "passes_summer_ndvi", "high_quality", "taller_than_3m", "missing_planetscope_features",
               "predicted_genus", "confidence"]
    predictions = table[columns].copy()
    for number, genus in enumerate(genera):
        predictions[f"probability_{genus}"] = probabilities[:, number]
    predictions.to_parquet(output_directory / "predictions.parquet")

    # Check: the high-quality predictions should match run_genus_classifier.py's out-of-fold predictions.
    main_run_agreement = np.nan
    if pathlib.Path(arguments.main_run).exists():
        main_run = pd.read_parquet(arguments.main_run, columns=["polygon_id", MAIN_RUN_COLUMN])
        both = predictions[high_quality].merge(main_run, on="polygon_id")
        main_run_agreement = np.mean(both.predicted_genus == both[MAIN_RUN_COLUMN])
        print(f"High-quality predictions matching the main run: {main_run_agreement:.4f} of {len(both)} ({high_quality.sum()} high quality)")
    evaluation_sets = {
        "High quality (main run)": high_quality,
        "High quality, > 3 m tall": high_quality & tall,
        "Miller-like expanded: + other genera (NDVI filter, > 3 m)": table.passes_summer_ndvi.to_numpy() & tall,
        "Expanded + NDVI failures (all genera, > 3 m)": tall,
    }
    rows, per_genus = [], {}
    for name, inside in evaluation_sets.items():
        scores, genus_table = set_scores(table.genus.to_numpy()[inside], table.predicted_genus.to_numpy()[inside], genera)
        rows.append({"test_set": name, **scores})
        per_genus[name] = genus_table
    set_table = pd.DataFrame(rows)
    print(set_table.to_string(index=False))

    strata = {
        "High quality": high_quality,
        "Other genera, pass NDVI": ~table.in_common_genera.to_numpy() & table.passes_summer_ndvi.to_numpy(),
        "Modelled genera, fail NDVI": table.in_common_genera.to_numpy() & ~table.passes_summer_ndvi.to_numpy(),
        "Other genera, fail NDVI": ~table.in_common_genera.to_numpy() & ~table.passes_summer_ndvi.to_numpy(),
    }
    stratum_table = pd.DataFrame(
        [
            {
                "stratum": name,
                "crowns": inside.sum(),
                "taller_than_3m": (inside & tall).sum(),
                "overall_accuracy": np.mean(table.genus.to_numpy()[inside & tall] == table.predicted_genus.to_numpy()[inside & tall]),
                "mean_confidence": table.confidence.to_numpy()[inside & tall].mean(),
                "with_missing_planetscope": (inside & has_missing).sum(),
            }
            for name, inside in strata.items()
        ]
    )

    miller_name = list(evaluation_sets)[2]
    genus_comparison = per_genus[list(evaluation_sets)[0]].merge(per_genus[miller_name], on="genus", suffixes=("_high_quality", "_expanded"))
    others = other_genera_predictions(table[evaluation_sets[miller_name]], genera)
    thresholds = confidence_thresholds(table[evaluation_sets[miller_name]], genera)

    for name, frame in {
        "funnel": funnel,
        "test_set_scores": set_table,
        "strata": stratum_table,
        "per_genus": genus_comparison,
        "other_genera_predictions": others,
        "confidence_thresholds": thresholds,
    }.items():
        frame.to_csv(output_directory / f"{name}.csv", index=False)

    lines = [
        "# Expanded test set (after Miller et al. 2026)",
        "",
        f"Model: XGBoost, balanced class weights, trained on high-quality crowns of the {len(genera)} common genera; "
        f"per-year 14-day PlanetScope (4b 2018-2025, 8b 2021-2025) + LiDAR; 5 folds grouped by {arguments.tile_size_m:g} m tiles. "
        "Every crown is predicted by the model of the fold holding its tile. "
        f"Share of high-quality predictions identical to run_genus_classifier.py: {main_run_agreement:.4f}.",
        "",
        "Balanced accuracy and macro F1 are over the modelled genera; precision (user's accuracy) counts predictions on crowns of every genus, "
        "and crowns of other genera are always wrong.",
        "",
        "## Test sets",
        "",
        markdown_table(set_table),
        "",
        "## Strata (overall accuracy and confidence of crowns > 3 m tall)",
        "",
        markdown_table(stratum_table),
        "",
        f"## Per genus: high quality vs {miller_name}",
        "",
        markdown_table(genus_comparison),
        "",
        f"## Crowns of other genera ({miller_name}): what they are predicted as",
        "",
        markdown_table(others),
        "",
        f"## Confidence thresholds ({miller_name})",
        "",
        "Confidence is the highest class probability.",
        "",
        markdown_table(thresholds),
        "",
    ]
    (output_directory / "expanded_test_set_report.md").write_text("\n".join(lines))
    print(f"Wrote {output_directory / 'expanded_test_set_report.md'}")


if __name__ == "__main__":
    main()
