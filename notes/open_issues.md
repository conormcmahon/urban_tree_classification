# Open issues and ideas to revisit

A running list of known shortcuts, temporary workarounds and ideas. Add to it
as we go; mark items done with a date rather than deleting them.

## Temporary workarounds in the current Philadelphia run (fix later)

1. **PlanetScope is sampled at stem points, not crown polygons.**
   - The current samples (`ps_data_temporary/all_trees_sampled_reflectance`) are at inventory stem locations. Miller samples one pixel at each crown polygon's centroid, for training and prediction alike.
   - Consequences:
     - we can train but cannot predict unlabeled polygons;
     - a stem at a crown edge may sample a mixed or neighbouring pixel;
     - training (stem) and future prediction (centroid) positions differ.
   - Fix: re-sample all UVM polygons at centroids (or polygon means) and join labels by polygon. Conor is building matched-scale datasets.
2. **Merged same-genus polygons use the largest stem's spectra.** `training_table` joins on the labeling stem (`tree_id`), which for `same_genus_merged` crowns is the largest stem. This goes away with fix 1.
3. **Daily aggregation is a mean of all accepted scenes.**
   - The intended default is the highest-sun-elevation scene per tree and day (`--daily-aggregation max_sun_elevation`, already the script default). It needs a `sun_elevation` column, which the sample data lacks.
   - Current runs pass `--daily-aggregation mean`. Fix: add per-scene sun elevation to the samples (slow, given transfer limits).
4. **No tree condition or structure flags for Philadelphia.**
   - `CONDITION` is empty and there is no structure field, so Miller's "Full" / Excellent-Good-Fair filter can't be applied. Only the summer NDVI filter removes dead or removed trees.
   - Options:
     - find an inventory export with condition;
     - add LiDAR checks (minimum height or points; crown size vs DBH-expected size).

## PlanetScope feature design

5. **The per-band acceptance filter means indices mix days.** Each band's monthly composite uses its own accepted days. A normalized difference of two composites can then come from different day sets, if one band was rejected on days the other was kept. Alternative: require both bands accepted for each index's inputs. (Summer NDVI already requires both.)
6. **Acceptance thresholds and down-weighting.**
   - `norm_accepted` uses fixed thresholds (e.g. minimum normalization R²). We could loosen them to keep more data, or keep uncertain observations with lower weight rather than dropping them, e.g. weights from the normalization fit quality.
   - See `planetscope_data_loss.md` for how much data the filter drops.
7. **How many years are needed?** Test classifier accuracy with fewer years, e.g. 3 instead of 8 (2018-2025). Fewer years save storage and PlanetScope quota and allow tracking change over time, but may cost accuracy.
   - **First result** (`temporal_experiments_report.md`, monthly periods, PlanetScope + LiDAR, balanced accuracy): 8 years 0.653, 2021-2025 0.652, 2023-2025 0.632, 2021-2023 0.633, 2024-2025 0.605, 2025 only 0.591. Three years costs ~0.02 at monthly periods, but 3 years at 7-10-day periods (0.661-0.665) beats 8 years monthly. Still to test: per-year composites (change tracking), and whether 3-year results depend on which 3 years.
8. **Finer time steps.**
   - Monthly composites pool all years, so no tree-month is empty even after filtering. Finer steps (half-months, or per-year composites) would expose gaps much sooner; check `data_loss_days_per_tree_month.csv`.
   - Years with more observations also weigh more in each pooled month.
   - **First result:** with 8 years, 14/10/7-day periods score 0.680/0.684/0.679 vs 0.653 monthly (+0.03). Gaps are rare: no tree has an empty period at 14 or 10 days over 8 years; at 7 days 13% of trees have one (0.1-0.2% of values). With 3 years, every tree has a gap at 7 days (2.2% of values). Filling gaps (circular interpolation), leaving them NaN for the model, and dropping trees with gaps all score within ~0.01; dropping is never better, so fill or leave missing. ~10-day periods look like the sweet spot; costs 3x the features (1,512 vs 504 PlanetScope columns).
8a. **Temporal aggregation method.**
   - Fixed-period means (month or N-day bins pooled across years) are a first pass.
   - Alternatives:
     - fit a smooth seasonal curve per tree and band (e.g. a spline, or harmonic/Fourier terms) and sample it at fixed intervals. This handles gaps and uneven sampling without binning.
     - weight observations by uncertainty in the fit (see item 6).
   - `run_temporal_experiments.py` compares 12/26/36/52 periods per year with circular gap filling, leaving gaps missing, or dropping trees with gaps.
8b. **Phenometrics.** Miller's preliminary (unpublished) work found that classifiers trained on fitted phenometrics (start and end of season, etc.) did worse than monthly composites. It's unclear whether phenometrics were fitted for all bands or only for greenness. Worth retesting with per-band phenometrics, or phenometrics added to the composites rather than replacing them.
9. **Window choices.** 4b uses 2018-2025, 8b 2021-2025 (8-band data begins mid-2020, ~60% of scenes in 2021). 2026 is excluded as a partial year.

10a. **The summer NDVI filter removes 28% of sampled trees** (43,458 of 154,925 have at least one summer at or below 0.3, 2018-2025).
   - It hits small stems hardest: 57% of stems at or under 10 cm DBH fail, vs 2% above 60 cm.
   - 17,545 trees fail in all eight years, so their stem pixel never looks like canopy. Likely causes:
     - small or young trees much smaller than a 3 m pixel;
     - stems at crown edges sampling pavement (stem-point sampling, item 1).
   - Among labeling stems: 22% of single-stem crowns fail, but only 9-11% of dominant and merged crowns (bigger crowns).
   - Revisit once samples are at crown centroids. Also consider a per-year or "most years" rule, since a strict every-year rule removes trees planted after 2018.

## Classifier and evaluation

10. **Genus list.** We use the 15 genera covering 85% of labeled crowns; Miller used 18 chosen genera. Revisit, and expect different genera in other cities.
11. **Model and split differ from Miller.** We use gradient boosting with balanced class weights and tile-grouped 5-fold CV. Miller used unweighted XGBoost with a random 80/20 split.    **Result** (`validation_design_report.md`): random 5-fold or 80/20 splits score ~0.04 higher balanced accuracy than tile-grouped (PlanetScope + LiDAR 0.695-0.698 vs 0.655; overall accuracy 0.754-0.760 vs 0.735): spatial leakage among neighbours is real but modest. Unweighted training raises overall accuracy by ~0.01-0.02 but lowers balanced accuracy by ~0.07 (common genera win). Miller-equivalent numbers for comparison with the paper: OA 0.776 / BA 0.632. Keep tile-grouped CV and balanced weights; report both OA and BA.
12. **Size sensitivity.**
    - DBH filters can only apply to training data, since unlabeled crowns at prediction time have no stem. Crown-size filters can apply to both.
    - `run_genus_classifier.py` tests both against size-matched random subsets.
    - First result (2026-12-17): training filters don't help. DBH > 10.16 cm is within 1 point of its random control, and crown diameter >= 6 m costs ~3-4 points, even when scored on large crowns. Accuracy rises steeply with tree size, so report per-crown confidence or size-stratified accuracy rather than filtering.
13. **Expanded test set.** Miller also reported accuracy on an expanded test set of trees that fail the quality filters, a fairer estimate of map accuracy. We should report it too, e.g. for ambiguous or multi-stem crowns and trees failing the NDVI filter.
14. **Planting context.** Street, park and yard trees differ structurally and spectrally (Chi et al. 2025, in `urban_lidar_processing/literature_summary.md`). Test a context covariate or separate models.
