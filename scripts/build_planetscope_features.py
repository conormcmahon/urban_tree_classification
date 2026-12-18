"""Build per-tree PlanetScope features and a data-loss report.

Reads the per-scene tree sample dataset (a hive-partitioned parquet
directory, one file per genus and tree group, each holding complete trees),
and for every tree builds Miller-style monthly composite features with
planetscope.process_trees. Values whose normalization was not accepted are
dropped band by band, and the report says how much data that removes.

Inputs:
    --input: parquet directory of per-scene samples (date, treeid,
        <band>_reflectance_norm, <band>_norm_accepted, ...).
Outputs (in --output):
    planetscope_features.parquet: one row per tree (treeid): raw and
        z-scored monthly composites (4b_*, 4b_z_*, 8b_*, 8b_z_*) and summer
        NDVI per year (summer_ndvi_YYYY).
    planetscope_daily_counts.parquet: per tree and calendar month, days
        with a present and an accepted value, per composite set and band.
    planetscope_scene_counts.csv: citywide scene values present and
        accepted per set, band, year and month.
    planetscope_data_loss.md (+ CSV tables): summary of data lost to the
        acceptance filter.

Usage:
    uv run python scripts/build_planetscope_features.py --daily-aggregation mean
"""

import argparse
import concurrent.futures
import pathlib
import time

import pandas as pd

from urban_tree_classification.reporting import markdown_table
from urban_tree_classification import planetscope, scene_tasks

DEFAULT_INPUT = "/mnt/e/Philadelphia/LiDAR/ps_data_temporary/all_trees_sampled_reflectance"
DEFAULT_OUTPUT = "/mnt/e/Philadelphia/LiDAR/outputs/classification/planetscope"


def parse_arguments():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", default=DEFAULT_INPUT, help="Per-scene sample parquet directory.")
    parser.add_argument("--output", default=DEFAULT_OUTPUT, help="Output directory.")
    parser.add_argument(
        "--daily-aggregation",
        choices=planetscope.DAILY_AGGREGATION_METHODS,
        default=planetscope.DEFAULT_DAILY_AGGREGATION,
        help="How scenes of one tree and day are combined (default: %(default)s; needs sun_elevation).",
    )
    parser.add_argument("--workers", type=int, default=4, help="Tasks processed at once (each at most ~2M rows).")
    parser.add_argument("--limit-files", type=int, default=None, help="Process only this many files (for testing).")
    return parser.parse_args()


def process_task(path, tree_ids, daily_aggregation):
    """Features and counts for the given (complete) trees of one parquet file."""
    first_year = min(s.first_year for s in planetscope.DEFAULT_COMPOSITE_SETS)
    last_year = max(s.last_year for s in planetscope.DEFAULT_COMPOSITE_SETS)
    scenes = scene_tasks.read_scenes(path, tree_ids, first_year, last_year)
    return planetscope.process_trees(scenes, daily_aggregation=daily_aggregation)


def build(files, daily_aggregation, workers):
    """Run process_task over all files (split into tasks) and concatenate the results."""
    tasks = scene_tasks.plan_tasks(files)
    print(f"  {len(tasks)} tasks of at most ~{scene_tasks.MAX_ROWS_PER_TASK:,} rows", flush=True)
    results = {"features": [], "daily_counts": [], "scene_counts": [], "accepted_dates": []}
    started = time.time()
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(process_task, path, tree_ids, daily_aggregation) for path, tree_ids in tasks]
        for done_count, future in enumerate(concurrent.futures.as_completed(futures), start=1):
            result = future.result()
            for key in results:
                results[key].append(result[key])
            elapsed = time.time() - started
            remaining = elapsed / done_count * (len(tasks) - done_count)
            print(f"  {done_count}/{len(tasks)} tasks ({elapsed / 60:.1f} min, ~{remaining / 60:.1f} min left)", flush=True)
    return {
        "features": pd.concat(results["features"]).sort_index(),
        "daily_counts": pd.concat(results["daily_counts"]).sort_index(),
        "scene_counts": pd.concat(results["scene_counts"]).groupby(
            ["composite_set", "year", "month", "band", "kind"], as_index=False
        )["scene_values"].sum(),
        "accepted_dates": pd.concat(results["accepted_dates"]).drop_duplicates(),
    }


def full_tree_month_grid(daily_counts, tree_ids):
    """daily_counts with a row (zeros) for every tree and month."""
    grid = pd.MultiIndex.from_product([tree_ids, planetscope.MONTHS], names=["treeid", "month"])
    return daily_counts.reindex(grid, fill_value=0)


def complete_trees(daily_counts, composite_set, kind):
    """Trees with at least one day of every band in every month."""
    columns = [f"{composite_set.name}_{band}_days_{kind}" for band in composite_set.bands]
    has_all = daily_counts[columns].gt(0).all(axis=1)
    return has_all.groupby(level="treeid").all()


def data_loss_tables(build_result):
    """Summary tables of the acceptance filter's effect."""
    tree_ids = build_result["features"].index
    counts = full_tree_month_grid(build_result["daily_counts"], tree_ids)
    tables = {}

    # 1. Scene values kept, per set and band.
    scene_counts = build_result["scene_counts"]
    totals = scene_counts.pivot_table(index=["composite_set", "band"], columns="kind", values="scene_values", aggfunc="sum")
    totals["share_accepted"] = totals["accepted"] / totals["present"]
    tables["scene_values_by_band"] = totals.reset_index()

    # 2. Days per tree and calendar month (present vs accepted), per set and band.
    rows = []
    for composite_set in planetscope.DEFAULT_COMPOSITE_SETS:
        for band in composite_set.bands:
            for month in planetscope.MONTHS:
                month_counts = counts.xs(month, level="month")
                present = month_counts[f"{composite_set.name}_{band}_days_present"]
                accepted = month_counts[f"{composite_set.name}_{band}_days_accepted"]
                rows.append(
                    {
                        "composite_set": composite_set.name,
                        "band": band,
                        "month": month,
                        "median_days_present": present.median(),
                        "median_days_accepted": accepted.median(),
                        "share_trees_no_present_day": (present == 0).mean(),
                        "share_trees_no_accepted_day": (accepted == 0).mean(),
                    }
                )
    tables["days_per_tree_month"] = pd.DataFrame(rows)

    # 3. Trees with a complete 12-month composite, with and without the filter.
    rows = []
    for composite_set in planetscope.DEFAULT_COMPOSITE_SETS:
        rows.append(
            {
                "composite_set": composite_set.name,
                "trees": len(tree_ids),
                "complete_without_filter": int(complete_trees(counts, composite_set, "present").sum()),
                "complete_with_filter": int(complete_trees(counts, composite_set, "accepted").sum()),
            }
        )
    tables["complete_trees"] = pd.DataFrame(rows)

    # 4. Citywide dates with any accepted value, per year (red and NIR shown).
    dates = build_result["accepted_dates"]
    dates = dates[dates.band.isin(["red", "nir", "rededge"])]
    dates = dates.assign(year=pd.to_datetime(dates.date).dt.year)
    tables["accepted_dates_per_year"] = (
        dates.groupby(["composite_set", "band", "year"]).date.nunique().unstack("year").reset_index()
    )

    # 5. The summer NDVI filter (every year above 0.3; missing years fail).
    ndvi = build_result["features"].filter(like="summer_ndvi_")
    tables["summer_ndvi_filter"] = pd.DataFrame(
        {
            "trees": [len(ndvi)],
            "any_year_missing": [int(ndvi.isna().any(axis=1).sum())],
            "any_year_at_or_below_0.3": [int((ndvi <= 0.3).any(axis=1).sum())],
            "pass": [int((ndvi > 0.3).all(axis=1).sum())],
        }
    )
    return tables



def write_report(tables, output_directory, daily_aggregation, input_path):
    """Markdown summary of the data-loss tables."""
    days = tables["days_per_tree_month"]
    shown = days[
        ((days.composite_set == "4b") & (days.band == "red")) | ((days.composite_set == "8b") & (days.band == "rededge"))
    ]
    lines = [
        "# PlanetScope features: data lost to the per-band acceptance filter",
        "",
        f"Input: `{input_path}`. Daily aggregation: `{daily_aggregation}`.",
        "Composite sets: " + "; ".join(
            f"{s.name} = {', '.join(s.bands)} over {s.first_year}-{s.last_year}"
            + (" (8-band scenes only)" if s.eight_band_scenes_only else "")
            for s in planetscope.DEFAULT_COMPOSITE_SETS
        ) + ".",
        "",
        "## Scene values accepted, by band",
        "",
        markdown_table(tables["scene_values_by_band"]),
        "",
        "## Trees with a complete 12-month composite",
        "",
        "A tree needs at least one day of every band in every calendar month (pooled across years); "
        "otherwise it has missing features and is dropped from the classifier.",
        "",
        markdown_table(tables["complete_trees"]),
        "",
        "## Days per tree and calendar month (4b red and 8b red edge shown; all bands in the CSV)",
        "",
        "Days pooled across all years of the window. 'No ... day' columns give the share of trees with none.",
        "",
        markdown_table(shown),
        "",
        "## Citywide dates with an accepted value, per year",
        "",
        markdown_table(tables["accepted_dates_per_year"], float_format="{:.0f}"),
        "",
        "## Summer NDVI filter (June-August NDVI > 0.3 in every year 2018-2025)",
        "",
        markdown_table(tables["summer_ndvi_filter"]),
        "",
    ]
    (output_directory / "planetscope_data_loss.md").write_text("\n".join(lines))


def main():
    arguments = parse_arguments()
    output_directory = pathlib.Path(arguments.output)
    output_directory.mkdir(parents=True, exist_ok=True)

    # Largest files first, so the slowest ones don't finish last alone.
    files = sorted(pathlib.Path(arguments.input).rglob("*.parquet"), key=lambda p: p.stat().st_size, reverse=True)
    if arguments.limit_files:
        files = files[: arguments.limit_files]
    print(f"Processing {len(files)} files with {arguments.workers} workers ({arguments.daily_aggregation} daily aggregation)")
    result = build(files, arguments.daily_aggregation, arguments.workers)

    result["features"].to_parquet(output_directory / "planetscope_features.parquet")
    result["daily_counts"].to_parquet(output_directory / "planetscope_daily_counts.parquet")
    result["scene_counts"].to_csv(output_directory / "planetscope_scene_counts.csv", index=False)

    tables = data_loss_tables(result)
    for name, table in tables.items():
        table.to_csv(output_directory / f"data_loss_{name}.csv", index=False)
    write_report(tables, output_directory, arguments.daily_aggregation, arguments.input)
    print(f"Wrote {len(result['features'])} trees x {result['features'].shape[1]} features to {output_directory}")


if __name__ == "__main__":
    main()
