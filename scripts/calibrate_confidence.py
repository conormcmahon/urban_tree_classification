"""Calibrate genus classifier confidence: per-crown correctness, per-genus cut-offs, genus composition.

Reads the out-of-fold predictions of run_expanded_test_set.py and, on the
Miller-like expanded set (crowns of any genus > 3 m tall with summer NDVI
> 0.3 every year; crowns of other genera are always wrong), fits:

1. Correctness models (calibration.PooledLogistic), by predicted genus:
     simple: logit confidence only, so each genus has one confidence
         cut-off for a target probability of being correct;
     full: adds the log ratio of the top two class probabilities and
         log crown diameter (and its square; accuracy peaks at medium crowns).
   Genus terms are shrunk toward a shared curve (partial pooling).
2. Per-genus confidence cut-offs for each target (--targets), by one or
   both rules (--rule):
     per-crown: the confidence at which a crown predicted as that genus has
         the target probability of being correct (simple model);
     genus-level: the lowest confidence at which all kept crowns of that
         genus are, together, at least the target share correct
         (calibration.set_level_cutoff). Keeps more crowns; bounds the
         accuracy of the set, not of each crown.
   Both get 95% intervals from a bootstrap over spatial tiles, and both are
   checked out-of-fold (genus-level cut-offs chosen on four folds, applied
   to the fifth).
3. Full-vector calibration (calibration.DirichletCalibrator) with an extra
   "Other" class for genera the classifier does not predict; summed
   calibrated probabilities estimate genus composition.

Evaluation is out-of-fold: calibrators are fit on four of the classifier's
five tile folds and applied to the fifth, and their penalties are chosen by
inner cross-validation grouped by tile within the four. The final models
(fit on all crowns) are saved for applying to map predictions.

Inputs: --predictions (run_expanded_test_set.py predictions.parquet).
Outputs (in --output): calibrated_predictions.parquet (out-of-fold),
calibration_models.json, CSV tables and calibration_report.md.

Usage:
    uv run python scripts/calibrate_confidence.py
    uv run python scripts/calibrate_confidence.py --targets 0.8 0.9 0.95 --rule genus-level
"""

import argparse
import json
import pathlib
import time

import numpy as np
import pandas as pd

from urban_tree_classification import calibration
from urban_tree_classification.reporting import markdown_table

DEFAULT_PREDICTIONS = "/mnt/e/Philadelphia/LiDAR/outputs/classification/expanded_test_set/predictions.parquet"
DEFAULT_OUTPUT = "/mnt/e/Philadelphia/LiDAR/outputs/classification/confidence_calibration"

OTHER = "Other"
TARGETS = (0.90, 0.95)
RULES = ("per-crown", "genus-level")
CORRECTNESS_PENALTIES = (0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0)
DIRICHLET_PENALTIES = (1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3)
BOOTSTRAP_COUNT = 200
MINIMUM_TILE_CROWNS = 50  # Composition is compared in tiles with at least this many crowns.
RANDOM_SEED = 0


def parse_arguments():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--predictions", default=DEFAULT_PREDICTIONS)
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    parser.add_argument("--bootstrap-count", type=int, default=BOOTSTRAP_COUNT)
    parser.add_argument("--targets", type=float, nargs="+", default=TARGETS, help="Target probabilities of being correct (default: %(default)s).")
    parser.add_argument("--rule", choices=(*RULES, "both"), default="both", help="Cut-off rule(s) (default: %(default)s).")
    return parser.parse_args()


def load_calibration_set(path):
    """Miller-like expanded crowns with their probabilities and correctness."""
    predictions = pd.read_parquet(path)
    crowns = predictions[predictions.passes_summer_ndvi & predictions.taller_than_3m].reset_index(drop=True)
    probability_columns = [c for c in crowns.columns if c.startswith("probability_")]
    genera = [c.removeprefix("probability_") for c in probability_columns]
    probabilities = crowns[probability_columns].to_numpy("float64")
    crowns["correct"] = crowns.genus == crowns.predicted_genus
    crowns["target_class"] = np.where(crowns.genus.isin(genera), crowns.genus, OTHER)
    log_diameter = np.log(crowns.crown_diameter_m.clip(lower=0.5))
    covariates = np.column_stack([calibration.top_two_log_ratio(probabilities), log_diameter, log_diameter**2])
    return crowns, genera, probabilities, covariates


# Model makers: (penalty) -> model; fitters and scorers take row indices.
def correctness_functions(crowns, covariates):
    confidence = crowns.confidence.to_numpy("float64")
    group = crowns.predicted_genus.to_numpy()
    correct = crowns.correct.to_numpy()

    def fit(model, rows, use_covariates):
        return model.fit(confidence[rows], group[rows], correct[rows], covariates[rows] if use_covariates else None)

    def predict(model, rows, use_covariates):
        return model.predict(confidence[rows], group[rows], covariates[rows] if use_covariates else None)

    return fit, predict, correct


def multiclass_log_loss(calibrated, classes, labels):
    position = {c: i for i, c in enumerate(classes)}
    index = np.array([position[label] for label in labels])
    return float(-np.mean(np.log(np.clip(calibrated[np.arange(len(index)), index], 1e-12, 1.0))))


def out_of_fold_calibration(crowns, probabilities, covariates, genera):
    """Out-of-fold correctness probabilities (simple, full) and calibrated class probabilities."""
    fit, predict, _ = correctness_functions(crowns, covariates)
    tiles = crowns.cv_tile.to_numpy()
    labels = crowns.target_class.to_numpy()
    classes = [*genera, OTHER]
    out = {"simple": np.full(len(crowns), np.nan), "full": np.full(len(crowns), np.nan)}
    calibrated = np.full((len(crowns), len(classes)), np.nan)
    chosen = []
    for fold in sorted(crowns.fold.unique()):
        started = time.time()
        train = np.flatnonzero(crowns.fold.to_numpy() != fold)
        test = np.flatnonzero(crowns.fold.to_numpy() == fold)
        row = {"fold": fold}
        for name, use_covariates in (("simple", False), ("full", True)):
            best, _ = calibration.choose_penalty(
                lambda penalty: calibration.PooledLogistic(penalty=penalty),
                lambda model, rows: fit(model, train[rows], use_covariates),
                lambda model, rows: calibration.log_loss(predict(model, train[rows], use_covariates), crowns.correct.to_numpy()[train[rows]]),
                CORRECTNESS_PENALTIES,
                tiles[train],
            )
            model = fit(calibration.PooledLogistic(penalty=best), train, use_covariates)
            out[name][test] = predict(model, test, use_covariates)
            row[f"{name}_penalty"] = best
        best, _ = calibration.choose_penalty(
            lambda penalty: calibration.DirichletCalibrator(penalty=penalty),
            lambda model, rows: model.fit(probabilities[train[rows]], labels[train[rows]]),
            lambda model, rows: multiclass_log_loss(model.predict(probabilities[train[rows]]), model.classes, labels[train[rows]]),
            DIRICHLET_PENALTIES,
            tiles[train],
        )
        dirichlet = calibration.DirichletCalibrator(penalty=best).fit(probabilities[train], labels[train])
        order = [list(dirichlet.classes).index(c) for c in classes]
        calibrated[test] = dirichlet.predict(probabilities[test])[:, order]
        row["dirichlet_penalty"] = best
        chosen.append(row)
        print(f"  fold {fold}: {row} ({time.time() - started:.0f} s)", flush=True)
    return out, calibrated, classes, pd.DataFrame(chosen)


def reliability(crowns, correctness):
    """Calibration error, log loss and Brier score of raw confidence and each correctness model."""
    sources = {"raw confidence": crowns.confidence.to_numpy("float64"), **{f"calibrated ({k})": v for k, v in correctness.items()}}
    rows = []
    for genus, inside in [("All", np.ones(len(crowns), bool))] + [
        (g, (crowns.predicted_genus == g).to_numpy()) for g in crowns.predicted_genus.value_counts().index
    ]:
        outcome = crowns.correct.to_numpy()[inside]
        row = {"predicted_genus": genus, "crowns": int(inside.sum()), "share_correct": outcome.mean()}
        for name, probability in sources.items():
            row[f"mean {name}"] = probability[inside].mean()
            row[f"ECE {name}"] = calibration.expected_calibration_error(probability[inside], outcome, bin_count=10)
        for name, probability in sources.items():
            row[f"log loss {name}"] = calibration.log_loss(probability[inside], outcome)
        rows.append(row)
    return pd.DataFrame(rows)


def reliability_bins(crowns, correctness, edges=np.linspace(0, 1, 11)):
    """Observed share correct by bin of each probability (for reliability diagrams)."""
    sources = {"raw confidence": crowns.confidence.to_numpy("float64"), **{f"calibrated ({k})": v for k, v in correctness.items()}}
    rows = []
    for name, probability in sources.items():
        bins = pd.cut(probability, edges, include_lowest=True)
        frame = pd.DataFrame({"bin": bins, "p": probability, "correct": crowns.correct.to_numpy()})
        for interval, group in frame.groupby("bin", observed=True):
            rows.append({"probability": name, "bin": str(interval), "crowns": len(group), "mean_probability": group.p.mean(), "share_correct": group.correct.mean()})
    return pd.DataFrame(rows)


def out_of_fold_genus_level_kept(crowns, genera, target):
    """Crowns kept by genus-level cut-offs chosen on the other four folds."""
    confidence = crowns.confidence.to_numpy("float64")
    group = crowns.predicted_genus.to_numpy()
    correct = crowns.correct.to_numpy()
    fold = crowns.fold.to_numpy()
    kept = np.zeros(len(crowns), bool)
    for number in np.unique(fold):
        for genus in genera:
            train = (fold != number) & (group == genus)
            test = (fold == number) & (group == genus)
            cutoff = calibration.set_level_cutoff(confidence[train], correct[train], target)
            if np.isfinite(cutoff):
                kept[test] = confidence[test] >= cutoff
    return kept


def selection_rules(crowns, correctness, genera, targets, rules):
    """(target, rule name, kept mask) for each target and rule, out-of-fold."""
    selections = []
    for target in targets:
        selections.append((target, f"raw confidence >= {target}", crowns.confidence.to_numpy("float64") >= target))
        if "per-crown" in rules:
            for name, probability in correctness.items():
                selections.append((target, f"per-crown, calibrated ({name}) >= {target}", probability >= target))
        if "genus-level" in rules:
            selections.append((target, f"genus-level {target}", out_of_fold_genus_level_kept(crowns, genera, target)))
    return selections


def rule_evaluation(crowns, selections):
    """Out-of-fold coverage and realized accuracy of each selection rule, overall and by predicted genus."""
    correct = crowns.correct.to_numpy()
    groups = [("All", np.ones(len(crowns), bool))] + [
        (g, (crowns.predicted_genus == g).to_numpy()) for g in crowns.predicted_genus.value_counts().index
    ]
    rows = []
    for target, rule, kept in selections:
        for genus, inside in groups:
            selected = kept & inside
            rows.append(
                {
                    "target": target,
                    "rule": rule,
                    "predicted_genus": genus,
                    "share_kept": selected.sum() / inside.sum(),
                    "realized_accuracy": correct[selected].mean() if selected.any() else np.nan,
                }
            )
    return pd.DataFrame(rows)


def cutoffs_for(rule, confidence, group, correct, genera, targets, penalty):
    """target -> array of per-genus cut-offs (NaN = target never reached) for one rule."""
    if rule == "per-crown":
        model = calibration.PooledLogistic(penalty=penalty).fit(confidence, group, correct)
        return {target: model.confidence_for(target, np.asarray(genera)) for target in targets}
    return {
        target: np.array([calibration.set_level_cutoff(confidence[group == g], correct[group == g], target) for g in genera])
        for target in targets
    }


def tile_bootstrap_cutoffs(crowns, penalty, genera, targets, rules, bootstrap_count):
    """Cut-offs per rule, target and genus on all crowns, with 2.5-97.5% ranges over tile bootstraps."""
    confidence = crowns.confidence.to_numpy("float64")
    group = crowns.predicted_genus.to_numpy()
    correct = crowns.correct.to_numpy()
    rows_by_tile = list(crowns.groupby("cv_tile").indices.values())
    random = np.random.default_rng(RANDOM_SEED)
    draws = {(rule, target): [] for rule in rules for target in targets}
    for _ in range(bootstrap_count):
        picked = random.integers(0, len(rows_by_tile), len(rows_by_tile))
        rows = np.concatenate([rows_by_tile[i] for i in picked])
        for rule in rules:
            for target, values in cutoffs_for(rule, confidence[rows], group[rows], correct[rows], genera, targets, penalty).items():
                draws[(rule, target)].append(values)
    table = []
    for rule in rules:
        estimates = cutoffs_for(rule, confidence, group, correct, genera, targets, penalty)
        for target in targets:
            draw = np.array(draws[(rule, target)])  # bootstrap x genus
            for index, genus in enumerate(genera):
                inside = group == genus
                values = draw[:, index]
                reachable = np.isfinite(values) & (values < 1.0 - 1e-6)
                estimate = estimates[target][index]
                table.append(
                    {
                        "rule": rule,
                        "target": target,
                        "predicted_genus": genus,
                        "predicted_crowns": int(inside.sum()),
                        "confidence_cutoff": estimate,
                        "interval_low": np.nanpercentile(values[reachable], 2.5) if reachable.any() else np.nan,
                        "interval_high": np.nanpercentile(values[reachable], 97.5) if reachable.any() else np.nan,
                        "share_of_bootstraps_reachable": reachable.mean(),
                        "share_of_predictions_at_or_above": (confidence[inside] >= estimate).mean() if np.isfinite(estimate) else 0.0,
                        "accuracy_at_or_above": correct[inside & (confidence >= estimate)].mean()
                        if np.isfinite(estimate) and np.any(inside & (confidence >= estimate))
                        else np.nan,
                        # Per-crown only: a cut-off above every observed confidence extrapolates the fitted curve.
                        "extrapolated": bool(rule == "per-crown" and (np.isnan(estimate) or estimate > confidence[inside].max())),
                    }
                )
    return pd.DataFrame(table)


def composition(crowns, probabilities, calibrated, genera, classes):
    """Genus shares per tile and citywide: truth vs hard predictions, raw and calibrated probability sums."""
    true_counts = pd.get_dummies(crowns.target_class).reindex(columns=classes, fill_value=0).to_numpy(float)
    hard = pd.get_dummies(crowns.predicted_genus).reindex(columns=classes, fill_value=0).to_numpy(float)
    raw = np.column_stack([probabilities, np.zeros(len(crowns))])
    estimates = {"hard predictions": hard, "raw probability sums": raw, "calibrated probability sums": calibrated}
    tile_rows = []
    for tile, rows in crowns.groupby("cv_tile").indices.items():
        if len(rows) < MINIMUM_TILE_CROWNS:
            continue
        truth = true_counts[rows].sum(axis=0) / len(rows)
        row = {"cv_tile": tile, "crowns": len(rows)}
        for name, values in estimates.items():
            # Total variation distance between estimated and true genus shares.
            row[name] = 0.5 * np.abs(values[rows].sum(axis=0) / len(rows) - truth).sum()
        tile_rows.append(row)
    tile_table = pd.DataFrame(tile_rows)
    weights = tile_table.crowns / tile_table.crowns.sum()
    summary = pd.DataFrame(
        [{"estimate": name, "tiles": len(tile_table), "crown_weighted_mean_share_error": float((tile_table[name] * weights).sum())} for name in estimates]
    )
    citywide = pd.DataFrame({"class": classes, "true_crowns": true_counts.sum(axis=0)})
    for name, values in estimates.items():
        citywide[name] = values.sum(axis=0)
    return summary, citywide, tile_table


def model_parameters(simple, full, dirichlet, classes):
    def pooled(model):
        return {
            "penalty": model.penalty,
            "groups": list(map(str, model.groups)),
            "shared": model.shared.tolist(),
            "group_intercepts": model.group_intercepts.tolist(),
            "group_slopes": model.group_slopes.tolist(),
            "covariate_mean": None if model.covariate_mean is None else model.covariate_mean.tolist(),
            "covariate_scale": None if model.covariate_scale is None else model.covariate_scale.tolist(),
        }

    return {
        "correctness_simple": {**pooled(simple), "inputs": ["logit(confidence)"]},
        "correctness_full": {**pooled(full), "inputs": ["logit(confidence)", "log(p1/p2)", "log(crown diameter m)", "log(crown diameter m)^2"]},
        "dirichlet": {
            "penalty": dirichlet.penalty,
            "classes": list(map(str, dirichlet.classes)),
            "coefficients": dirichlet.model.coef_.tolist(),
            "intercepts": dirichlet.model.intercept_.tolist(),
            "inputs": "log of the classifier's class probabilities, columns in genus order",
            "report_classes": classes,
        },
    }


def main():
    arguments = parse_arguments()
    output_directory = pathlib.Path(arguments.output)
    output_directory.mkdir(parents=True, exist_ok=True)
    targets = tuple(arguments.targets)
    rules = RULES if arguments.rule == "both" else (arguments.rule,)
    crowns, genera, probabilities, covariates = load_calibration_set(arguments.predictions)
    print(f"{len(crowns)} crowns ({(crowns.target_class == OTHER).sum()} of other genera), share correct {crowns.correct.mean():.3f}")

    print("Out-of-fold calibration:")
    correctness, calibrated, classes, penalties = out_of_fold_calibration(crowns, probabilities, covariates, genera)
    reliability_table = reliability(crowns, correctness)
    bins_table = reliability_bins(crowns, correctness)
    rule_table = rule_evaluation(crowns, selection_rules(crowns, correctness, genera, targets, rules))
    composition_summary, citywide, tile_table = composition(crowns, probabilities, calibrated, genera, classes)

    print("Final models and tile bootstrap:")
    fit, _, correct = correctness_functions(crowns, covariates)
    tiles = crowns.cv_tile.to_numpy()
    all_rows = np.arange(len(crowns))
    final_penalties = {}
    for name, use_covariates in (("simple", False), ("full", True)):
        final_penalties[name], _ = calibration.choose_penalty(
            lambda penalty: calibration.PooledLogistic(penalty=penalty),
            lambda model, rows: fit(model, rows, use_covariates),
            lambda model, rows, u=use_covariates: calibration.log_loss(
                model.predict(crowns.confidence.to_numpy("float64")[rows], crowns.predicted_genus.to_numpy()[rows], covariates[rows] if u else None),
                correct[rows],
            ),
            CORRECTNESS_PENALTIES,
            tiles,
        )
    labels = crowns.target_class.to_numpy()
    final_penalties["dirichlet"], _ = calibration.choose_penalty(
        lambda penalty: calibration.DirichletCalibrator(penalty=penalty),
        lambda model, rows: model.fit(probabilities[rows], labels[rows]),
        lambda model, rows: multiclass_log_loss(model.predict(probabilities[rows]), model.classes, labels[rows]),
        DIRICHLET_PENALTIES,
        tiles,
    )
    print(f"  penalties: {final_penalties}")
    cutoffs = tile_bootstrap_cutoffs(crowns, final_penalties["simple"], genera, targets, rules, arguments.bootstrap_count)
    simple_final = fit(calibration.PooledLogistic(penalty=final_penalties["simple"]), all_rows, False)
    full_final = fit(calibration.PooledLogistic(penalty=final_penalties["full"]), all_rows, True)
    dirichlet_final = calibration.DirichletCalibrator(penalty=final_penalties["dirichlet"]).fit(probabilities, labels)
    (output_directory / "calibration_models.json").write_text(json.dumps(model_parameters(simple_final, full_final, dirichlet_final, classes), indent=1))

    out = crowns[["polygon_id", "tree_id", "genus", "predicted_genus", "confidence", "correct", "cv_tile", "fold"]].copy()
    out["p_correct_simple"] = correctness["simple"]
    out["p_correct_full"] = correctness["full"]
    for index, name in enumerate(classes):
        out[f"calibrated_probability_{name}"] = calibrated[:, index]
    out.to_parquet(output_directory / "calibrated_predictions.parquet")

    tables = {
        "fold_penalties": penalties,
        "reliability": reliability_table,
        "reliability_bins": bins_table,
        "rule_evaluation": rule_table,
        "cutoffs": cutoffs,
        "composition_summary": composition_summary,
        "composition_citywide": citywide,
        "composition_by_tile": tile_table,
    }
    for name, frame in tables.items():
        frame.to_csv(output_directory / f"{name}.csv", index=False)
    write_report(output_directory, crowns, reliability_table, rule_table, cutoffs, composition_summary, citywide, penalties, final_penalties)
    print(f"Wrote {output_directory / 'calibration_report.md'}")


def rule_tables(rule_table):
    """One markdown table per target: predicted genus x rule, cells 'share kept / realized accuracy'."""
    def cell(row):
        accuracy = "-" if np.isnan(row.realized_accuracy) else f"{row.realized_accuracy:.3f}"
        return f"{row.share_kept:.3f} / {accuracy}"

    lines = []
    for target, group in rule_table.groupby("target", sort=False):
        frame = group.assign(cell=group.apply(cell, axis=1)).pivot(index="predicted_genus", columns="rule", values="cell")
        frame = frame.reindex(index=group.predicted_genus.unique(), columns=group.rule.unique()).reset_index()
        lines += [f"Target {target}:", "", markdown_table(frame), ""]
    return lines


def write_report(output_directory, crowns, reliability_table, rule_table, cutoffs, composition_summary, citywide, penalties, final_penalties):
    overall = reliability_table[["predicted_genus", "crowns", "share_correct"] + [c for c in reliability_table.columns if c.startswith(("mean ", "ECE "))]]
    lines = [
        "# Confidence calibration (Miller-like expanded set)",
        "",
        f"{len(crowns)} crowns of any genus, > 3 m tall, summer NDVI > 0.3 every year; {(crowns.target_class == OTHER).sum()} are of genera "
        f"the classifier does not predict (always wrong). Share of predictions correct: {crowns.correct.mean():.3f}.",
        "",
        "Correctness models: logistic regression by predicted genus on logit confidence (simple), plus log(p1/p2) and log crown diameter "
        "and its square (full); genus intercepts and slopes shrunk toward a shared curve. Full-vector calibration: multinomial logistic "
        "regression on log class probabilities with an 'Other' class (Dirichlet calibration). All scores below are out-of-fold over the "
        "classifier's five tile folds; penalties chosen by inner 4-fold CV grouped by 1 km tile.",
        "",
        f"Penalties chosen per fold: {penalties.drop(columns='fold').to_dict('list')}; final models: {final_penalties}.",
        "",
        "## Reliability (out-of-fold): mean probability vs share correct, and expected calibration error (ECE, 10 equal-count bins)",
        "",
        markdown_table(overall),
        "",
        "## Keeping crowns at or above a target (out-of-fold)",
        "",
        "Cells: share of each genus's predictions kept / share of kept crowns correct. Rules: a fixed raw-confidence threshold; "
        "per-crown (keep crowns whose calibrated probability of being correct is at least the target; every kept crown meets it, so "
        "the kept set beats it); genus-level (keep crowns at or above the genus's cut-off, chosen on the other four folds so that the "
        "kept set is at least the target share correct; the held-out accuracy shows how well that transfers).",
        "",
        *rule_tables(rule_table),
        "## Per-genus confidence cut-offs (all crowns; 95% interval from a tile bootstrap)",
        "",
        "per-crown: the raw confidence at which a crown predicted as that genus has the target probability of being correct (simple "
        "model); 'extrapolated': above every observed confidence for that genus, so it rests on the shape of the curve. genus-level: the "
        "lowest confidence at which the genus's kept crowns are, together, at least the target share correct. 'accuracy_at_or_above': "
        "share correct among the crowns kept (in-sample).",
        "",
        markdown_table(cutoffs),
        "",
        "## Genus composition (out-of-fold)",
        "",
        f"Mean total variation distance between estimated and true genus shares within 1 km tiles with >= {MINIMUM_TILE_CROWNS} crowns "
        "(0 = exact, 1 = disjoint), weighted by crowns. Raw sums cannot assign any share to 'Other'.",
        "",
        markdown_table(composition_summary),
        "",
        "Citywide crown counts:",
        "",
        markdown_table(citywide, float_format="{:.0f}"),
        "",
    ]
    (output_directory / "calibration_report.md").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
