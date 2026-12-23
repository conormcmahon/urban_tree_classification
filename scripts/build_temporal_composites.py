r"""Band composites for several year windows and period lengths (temporal sensitivity tests).

For the labeled stems of the common genera (or, with --stems labeled, of
every genus, e.g. for an expanded test set), aggregates accepted scene
values to daily values once (planetscope.aggregate_daily), then for each
TemporalConfig averages them by period (calendar month or N-day bins of the
year) over that config's years. Only band composites are stored; indices,
gap filling and z-scores are computed by run_temporal_experiments.py, so
different gap-handling choices can be compared without rebuilding.

Inputs:
    --input: per-scene sample parquet directory.
    --labels: crown labels parquet (selects the stems to process).
    --stems: common (labeled stems of the common genera; default) or
        labeled (labeled stems of every genus).
    --configs: optional regular expression; only configs whose name
        matches are built (e.g. '^(\d{4})-\1_14$' for single-year 14-day).
Outputs (in --output):
    composites_<config>.parquet: one row per tree (treeid), columns
        <set>_<band>_p<NN> for sets 4b and 8b.
    configs.csv: the configurations (name, years per set, period).

Usage:
    uv run python scripts/build_temporal_composites.py --daily-aggregation mean
    uv run python scripts/build_temporal_composites.py --daily-aggregation mean --stems labeled \
        --configs '^(\d{4})-\1_14$' --output .../temporal_composites_all_labeled
"""

import argparse
import concurrent.futures
import pathlib
import re
import shutil
import time

import pandas as pd

from urban_tree_classification import planetscope, scene_tasks, training_table

DEFAULT_INPUT = "/mnt/e/Philadelphia/LiDAR/ps_data_temporary/all_trees_sampled_reflectance"
DEFAULT_LABELS = "/mnt/e/Philadelphia/LiDAR/outputs/philadelphia_crown_labels.parquet"
DEFAULT_OUTPUT = "/mnt/e/Philadelphia/LiDAR/outputs/classification/temporal_composites"

ALL_YEARS = ((2018, 2025), (2021, 2025))  # 4b and 8b windows of the main run.
PERIODS = ("month", 14, 10, 7)
UNPOOLED_PERIODS = ("month", 14, 10, 7)


def year_window(first, last):
    """Same years for both sets."""
    return ((first, last), (first, last))


def make_configs():
    """Period lengths for all years and the last 3 years; fewer years at monthly periods; single years."""
    windows = {"2018-2025": ALL_YEARS, "2023-2025": year_window(2023, 2025)}
    configs = []
    for window_name, (four_band, eight_band) in windows.items():
        for period in PERIODS:
            configs.append(planetscope.TemporalConfig(f"{window_name}_{period}", four_band, eight_band, period))
    for first, last in ((2021, 2025), (2021, 2023), (2024, 2025)):
        four_band, eight_band = year_window(first, last)
        configs.append(planetscope.TemporalConfig(f"{first}-{last}_month", four_band, eight_band, "month"))
    # Single years, for unpooled (per-year) features. 8-band composites of
    # 2018-2020 are built but unused (too few 8-band scenes).
    for year in range(ALL_YEARS[0][0], ALL_YEARS[0][1] + 1):
        four_band, eight_band = year_window(year, year)
        for period in UNPOOLED_PERIODS:
            configs.append(planetscope.TemporalConfig(f"{year}-{year}_{period}", four_band, eight_band, period))
    return configs


CONFIGS = make_configs()


def parse_arguments():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", default=DEFAULT_INPUT)
    parser.add_argument("--labels", default=DEFAULT_LABELS)
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--daily-aggregation",
        choices=planetscope.DAILY_AGGREGATION_METHODS,
        default=planetscope.DEFAULT_DAILY_AGGREGATION,
        help="How scenes of one tree and day are combined (default: %(default)s; needs sun_elevation).",
    )
    parser.add_argument("--stems", choices=("common", "labeled"), default="common", help="Which labeled stems (default: %(default)s).")
    parser.add_argument("--configs", default=None, help="Regular expression; build only configs whose name matches.")
    parser.add_argument("--workers", type=int, default=4)
    return parser.parse_args()


def labeled_stem_ids(labels_path, common_only=True):
    """Labeling stems of labeled crowns, in the common genera only if common_only."""
    labels = pd.read_parquet(labels_path, columns=["match_type", "genus", "tree_id"])
    labels = labels[labels.match_type.isin(training_table.LABELED_MATCH_TYPES) & labels.genus.notna()]
    if common_only:
        labels = labels[labels.genus.isin(training_table.common_genera(labels))]
    return labels.tree_id.to_numpy()


def process_task(task_number, path, tree_ids, daily_aggregation, parts_directory, configs):
    """Write each config's band composites for one task's trees."""
    first_year = min(years[0] for config in configs for years in (config.four_band_years, config.eight_band_years))
    last_year = max(years[1] for config in configs for years in (config.four_band_years, config.eight_band_years))
    scenes = scene_tasks.read_scenes(path, tree_ids, first_year, last_year)
    scenes["date"] = pd.to_datetime(scenes["date"])
    is_eight_band = scenes[planetscope.value_column(planetscope.EIGHT_BAND_MARKER)].notna().to_numpy()
    accepted, _ = planetscope.mask_unaccepted(scenes, planetscope.EIGHT_BANDS)
    del scenes
    # Daily values once: 4b bands from all scenes, 8b bands from 8-band scenes only.
    daily = {
        "4b": (planetscope.aggregate_daily(accepted, planetscope.FOUR_BANDS, daily_aggregation), planetscope.FOUR_BANDS),
        "8b": (planetscope.aggregate_daily(accepted[is_eight_band], planetscope.EIGHT_BANDS, daily_aggregation), planetscope.EIGHT_BANDS),
    }
    tree_index = pd.Index(sorted(set(tree_ids)), name="treeid")
    for config in configs:
        tables = []
        for set_name, years in (("4b", config.four_band_years), ("8b", config.eight_band_years)):
            set_daily, bands = daily[set_name]
            composites = planetscope.period_composites(set_daily, bands, config.period, *years)
            tables.append(planetscope.wide_band_composites(composites, set_name, config.period).reindex(tree_index))
        directory = parts_directory / config.name
        directory.mkdir(parents=True, exist_ok=True)
        pd.concat(tables, axis=1).to_parquet(directory / f"part_{task_number:04d}.parquet")


def main():
    arguments = parse_arguments()
    output_directory = pathlib.Path(arguments.output)
    parts_directory = output_directory / "parts"
    shutil.rmtree(parts_directory, ignore_errors=True)
    parts_directory.mkdir(parents=True)

    configs = [c for c in CONFIGS if arguments.configs is None or re.search(arguments.configs, c.name)]
    if not configs:
        raise ValueError(f"No config matches {arguments.configs!r}.")
    files = sorted(pathlib.Path(arguments.input).rglob("*.parquet"))
    tree_ids = labeled_stem_ids(arguments.labels, common_only=arguments.stems == "common")
    tasks = scene_tasks.plan_tasks(files, wanted_tree_ids=tree_ids)
    print(f"{len(tree_ids)} labeled stems ({arguments.stems}), {len(tasks)} tasks, {len(configs)} configs, {arguments.daily_aggregation} daily aggregation")

    started = time.time()
    with concurrent.futures.ProcessPoolExecutor(max_workers=arguments.workers) as pool:
        futures = [
            pool.submit(process_task, number, path, ids, arguments.daily_aggregation, parts_directory, configs)
            for number, (path, ids) in enumerate(tasks)
        ]
        for done_count, future in enumerate(concurrent.futures.as_completed(futures), start=1):
            future.result()
            elapsed = time.time() - started
            print(f"  {done_count}/{len(tasks)} tasks ({elapsed / 60:.1f} min, ~{elapsed / done_count * (len(tasks) - done_count) / 60:.1f} min left)", flush=True)

    for config in configs:
        parts = sorted((parts_directory / config.name).glob("*.parquet"))
        pd.concat([pd.read_parquet(part) for part in parts]).sort_index().to_parquet(
            output_directory / f"composites_{config.name}.parquet"
        )
    shutil.rmtree(parts_directory)
    pd.DataFrame(
        [
            {
                "name": c.name,
                "four_band_first": c.four_band_years[0],
                "four_band_last": c.four_band_years[1],
                "eight_band_first": c.eight_band_years[0],
                "eight_band_last": c.eight_band_years[1],
                "period": c.period,
            }
            for c in configs
        ]
    ).to_csv(output_directory / "configs.csv", index=False)
    print(f"Wrote {len(configs)} composite tables to {output_directory}")


if __name__ == "__main__":
    main()
