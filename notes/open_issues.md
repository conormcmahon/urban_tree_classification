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
11. **Model and split differ from Miller.** We use gradient boosting with balanced class weights and tile-grouped 5-fold CV. Miller used unweighted XGBoost with a random 80/20 split.
   **Result** (`validation_design_report.md`): random 5-fold or 80/20 splits score ~0.04 higher balanced accuracy than tile-grouped (PlanetScope + LiDAR 0.695-0.698 vs 0.655; overall accuracy 0.754-0.760 vs 0.735): spatial leakage among neighbours is real but modest. Unweighted training raises overall accuracy by ~0.01-0.02 but lowers balanced accuracy by ~0.07 (common genera win). Miller-equivalent numbers for comparison with the paper: OA 0.776 / BA 0.632. **Decided (2026-12-18):** keep tile-grouped CV and balanced weights; report both OA and BA.
   - Tiles are now a square grid over crown centroids (`--tile-size-m`, default 1,000 m), not the provider's LiDAR tiles. Philadelphia's LiDAR tiles are 3,000 US ft (914 m). PlanetScope + LiDAR, monthly: LiDAR tiles BA 0.655 / OA 0.735 (441 tiles); 1 km grid 0.652 / 0.736 (379 tiles); 3 km grid 0.638 / 0.722 (58 tiles). Larger tiles score lower (less leakage, but fewer, less balanced folds). Open: choose the size from the range of spatial autocorrelation in genus (e.g. a variogram of same-genus neighbour rates), rather than by convention.
12. **Size sensitivity.**
    - DBH filters can only apply to training data, since unlabeled crowns at prediction time have no stem. Crown-size filters can apply to both.
    - `run_genus_classifier.py` tests both against size-matched random subsets.
    - First result (2026-12-17): training filters don't help. DBH > 10.16 cm is within 1 point of its random control, and crown diameter >= 6 m costs ~3-4 points, even when scored on large crowns. Accuracy rises steeply with tree size, so report per-crown confidence or size-stratified accuracy rather than filtering.
13. **Expanded test set.** Miller also reported accuracy on an expanded test set of trees that fail the quality filters, a fairer estimate of map accuracy. We should report it too, e.g. for ambiguous or multi-stem crowns and trees failing the NDVI filter.
    - **Result (2026-12-23, `run_expanded_test_set.py`, `expanded_test_set/`; per-year 14-day + LiDAR).** Each crown is predicted by the model of the fold holding its tile; the high-quality predictions reproduce the main run exactly. OA / kappa / BA:
      - High quality (our training filters, close to Miller's high-quality set): 0.817 / 0.785 / 0.699. Miller: OA 0.820, kappa 0.794 (random 80/20 split, early stopping on the test set).
      - Miller-like expanded (adds 9,313 crowns of 77 other genera, > 3 m, NDVI filter): 0.700 / 0.656 / 0.699. Miller: OA 0.721, kappa 0.686. Recall is unchanged; precision falls most for Acer (0.72 -> 0.59), Prunus (0.76 -> 0.54), Fraxinus and Quercus, which absorb most other-genus crowns (e.g. Cercis -> Prunus, Liriodendron / Koelreuteria / Cladrastis -> Acer, Juglans -> Fraxinus, Pinus / Taxodium -> Quercus).
      - Adding NDVI-failing crowns too: 0.670 / 0.625 / 0.666; modelled-genus crowns failing NDVI are 65% correct.
      - Confidence flags other genera: keeping predictions with probability >= 0.7 keeps 69% of crowns but only 29% of other-genus crowns, with OA 0.870; >= 0.9 keeps 52% at OA 0.939. Mapping should report confidence or an "other" class.
    - Not yet included: ambiguous mixed-genus crowns (7,073, no single label) and the 81 labeled crowns without PlanetScope samples. Unlike Miller, dominant-stem and same-genus-merged crowns are in both sets.
    - Open: train with an explicit "other" class, or calibrate a rejection threshold, before mapping.
14. **Planting context.** Street, park and yard trees differ structurally and spectrally (Chi et al. 2025, in `urban_lidar_processing/literature_summary.md`). Test a context covariate or separate models.
15. **Pooled vs per-year features.** Miller's newer (unpublished) tests found per-year features beat features pooled across years, likely because genus-specific one-year anomalies (e.g. delayed spring green-up in Platanus during sycamore anthracnose outbreaks) are averaged away by pooling. `run_year_pooling_experiments.py` compares pooled, per-year and both.
    - **Result (2026-12-19, XGBoost, PlanetScope + LiDAR, 1 km tiles; `year_pooling_report.md`).** OA / BA:

      | Window | Periods | Pooled | Per-year | Pooled + per-year |
      |---|---|---|---|---|
      | 2023-2025 | monthly | 0.753 / 0.629 | 0.775 / 0.648 | 0.776 / 0.650 |
      | 2018-2025 | monthly | 0.770 / 0.652 | 0.799 / 0.675 | 0.800 / 0.677 |
      | 2023-2025 | 14-day | 0.775 / 0.655 | 0.793 / 0.672 | 0.795 / 0.677 |
      | 2018-2025 | 14-day | 0.792 / 0.677 | 0.817 / 0.699 | 0.817 / 0.703 |

      Pooled 10-day + per-year monthly: 0.792 / 0.670 (3 years), 0.810 / 0.696 (8 years, 4,811 features). Per-year beats pooled in every setting and for every genus; adding pooled features on top gains little (BA +0.002-0.005).
    - The earlier scikit-learn runs (`year_pooling_hist_gradient_boosting/`) showed the same pattern.
    - **Shorter per-year periods (2026-12-22), OA / BA.** 10-day: 3 years pooled 0.782 / 0.661, per-year 0.795 / 0.675; 8 years pooled 0.797 / 0.683, per-year 0.817 / 0.702 (9,395 features, 7 h). 7-day: 3 years pooled 0.785 / 0.662, per-year 0.799 / 0.677; 8 years pooled 0.798 / 0.680, per-year not finished (13,555 features; stopped for low memory). Gains over 14-day are at most +0.005 BA at 2-3x the features and time, so 14-day per-year is the defensible default.
    - Single-year empty values grow with shorter periods (4b, 2019-2025): 0-6% monthly, 1-10% at 14 days, 3-17% at 10 days, 11-27% at 7 days; 2018 is 9 / 28 / 42 / 49%. Interpolation keeps accuracy flat even at 7 days.
    - Single-year gaps are common and were interpolated: at 14-day periods, 1-10% of values are empty in 2019-2025 and 27% in 2018 (4b). Both alternatives were tested later (below).
    - **Why Zelkova and Fraxinus gain (2026-12-22, `explain_per_year_gains.py`, `per_year_explanation/`).** Permutation importance on out-of-fold predictions, per-year 14-day + LiDAR:
      - Zelkova depends almost entirely on early April (period starting Apr 09) in 2024 and 2025: shuffling 2025 drops its F1 by 0.60, 2024 by 0.26, every other year by <= 0.02. It is not establishment: median summer NDVI is flat across years (no rise from 2018 to 2025), only 5% of stems have DBH <= 15 cm, and early-April coverage is complete in 2022-2023 too. Most likely leaf-out timing: in 2024-2025 the Apr 09 period caught Zelkova mid-leaf-out relative to other genera. Pooling averages it with years where it didn't. Real phenology, but the model leans on two specific springs, so it may not transfer to other years or cities.
      - Fraxinus uses autumn (Oct 08 - Nov 05, early leaf drop) in 2019 and 2022, again a few specific years.
      - The pattern holds generally: most genera rely on early April and late October / November, and 2022 is the single most useful year for many genera. 2018 contributes little to any genus except Tilia.
    - **Dropping 2018 and gap handling (2026-12-22, `run_gap_and_year_variants.py`).** OA / BA: 2018-2025 interpolated 0.817 / 0.699 (reproduces the earlier run); left missing (XGBoost handles NaN) 0.815 / 0.698; 2019-2025 interpolated 0.815 / 0.696; left missing 0.814 / 0.696. All within ~0.003, so 2018 is optional and interpolation is kept for simplicity.
    - Choices to revisit:
      - Per-year features are z-scored within each year (removing year-to-year level differences). Alternatives: z-score across all year-periods of a tree, or add per-year anomalies relative to the pooled curve (year minus pooled) as features.
      - Per-year features need every year at prediction time and tie the model to calendar years, which matters for transfer to other years/cities (see 16).
16. **Urban context and environmental covariates** (to add later). Candidates should be available for most US cities, ideally globally:
    - Urban form: impervious cover (Annual NLCD, US 30 m; global: GHSL built-up surface, ESA WorldCover / Dynamic World 10 m), building footprints and heights (LiDAR nDSM; Overture / Microsoft / Google Open Buildings; GHSL-BUILT-H, WSF3D), Local Climate Zones (global 100 m LCZ map, Demuzere et al. 2022), land use (OSM, Overture).
    - Planting context (item 14): distance to street centreline and road class, sidewalk, park polygons (OSM; ParkServe in the US), building setback; shading / sky view factor from the LiDAR DSM (shade also affects PlanetScope spectra).
    - Temperature: land surface temperature (Landsat 8/9 TIRS ~100 m; ECOSTRESS 70 m, multiple times of day; MODIS 1 km) and air temperature (Daymet 1 km and PRISM 800 m in the US; ERA5-Land globally). Growing/chilling degree days by year would also let per-year features be interpreted, and expressing time as thermal time rather than calendar date may help models transfer between cities.
    - Neighbourhood age / planting era: GHSL built-up epoch (global), housing year built (US Census ACS, parcels). Planting fashions (e.g. Pyrus in the 1970s-90s) make era informative.
    - Other imagery: NAIP (US, 0.6 m RGB-NIR, leaf-on, every 2-3 years) for crown texture and colour at sub-crown scale, e.g. a CNN on crown chips; Sentinel-2 / HLS (global, 10-30 m) for SWIR and red-edge bands PlanetScope lacks (usable for large crowns or as neighbourhood context); street-level imagery (Mapillary is open; see Beery et al. 2022, Auto Arborist).
    - Terrain and soil: DEM-derived elevation, slope, aspect, topographic wetness (LiDAR DTM; 3DEP; Copernicus DEM globally); soils (gSSURGO in the US, SoilGrids globally; urban soils are poorly mapped).
    - Stress and disturbance: drought indices by year (SPEI, gridMET), pest and disease records (USDA Forest Health aerial detection survey, emerald ash borer detections by county), artificial light at night (VIIRS, or street lamp points where mapped; light delays autumn leaf drop).
    - Neighbour context: predicted genera of nearby crowns (street trees are planted in same-genus runs); a two-stage or spatially smoothed model. Needs care to avoid leakage.
17. **Model is now XGBoost** (2026-12-18; was scikit-learn HistGradientBoosting, which ran out of memory at ~8,000 features and used early stopping on a random, not tile-grouped, 10% split).
    - Settings: 300 trees, learning rate 0.1, depth 6, 64 bins, 20% of features per tree, balanced weights, no early stopping. Chosen for speed from a few tests on the same folds; not tuned.
    - On 2018-2025 pooled monthly + LiDAR, XGBoost scores OA 0.770 / BA 0.652 vs 0.735 / 0.652 before. Balanced accuracy is unchanged; common genera improve.
    - Miller's script uses the test set for early stopping, so the published scores are probably somewhat optimistic.
    - **Results from before the switch** (period length, validation design) have not been rerun with XGBoost. Don't compare them directly with later numbers. Feature sets, size filters and gap handling were rerun (2026-12-23, `genus_classifier_xgboost/`).
    - **Main report with XGBoost, per-year 14-day (2026-12-23).** LiDAR only 0.417 / 0.353; 4b 0.789 / 0.651; 8b 0.792 / 0.655; 4b + 8b 0.803 / 0.671; PlanetScope + LiDAR 0.817 / 0.699 (OA / BA). LiDAR adds +0.028 BA on top of PlanetScope; it is the main input for Syringa, Malus and Prunus (small flowering trees). Weakest genera: Malus (F1 0.41, recall 0.27), Ulmus 0.55, Syringa 0.57, Fraxinus 0.60. Size filters confirm item 12: the DBH filter matches its random control, and training on crowns >= 6 m costs 0.03 BA overall.
18. **Per-year composites exist only for labeled stems.** `build_temporal_composites.py` processes only the ~70k labeled stems of the common genera, and `run_genus_classifier.py` now defaults to per-year 14-day features (`--design per-year-14`; `pooled-monthly` keeps the earlier features). Mapping all trees, or all crowns from centroids (item 1), needs composites for every tree: ~155k stems, ~43 composite tables today. Consider building only the configs the final model uses.

19. **Confidence calibration** (2026-12-23, `calibrate_confidence.py`, `confidence_calibration/`; module `calibration.py`). Fit out-of-fold on the Miller-like expanded set (64,915 crowns, 14% of other genera), folds = the classifier's tile folds, penalties by inner tile-grouped CV.
    - Raw confidence is overconfident (mean 0.80 vs 0.70 correct; ECE 0.10, up to 0.21 for Prunus). Correctness models by predicted genus (genus terms shrunk toward a shared curve) bring ECE to 0.010 (confidence only) and 0.006 (adding top-two gap and crown size). Small genera remain 0.03-0.075 off (Malus, Syringa, Styphnolobium, Fraxinus).
    - Per-genus confidence for a 95% chance of being correct ranges from 0.943 (Ulmus) to 0.999 (Styphnolobium), keeping 2% (Fraxinus) to 72% (Platanus) of predictions; crowns kept by this rule are 97.8% correct overall. This is a per-crown rule (`--rule per-crown`).
    - Genus-level rule (`--rule genus-level`, `calibration.set_level_cutoff`): the lowest confidence at which all kept crowns of a genus are together >= the target share correct. At 95% it keeps 46% of crowns vs 32% per-crown (Platanus from 0.67, 93% kept; Acer from 0.91). Chosen on four folds and scored on the fifth, it lands on target for large genera (0.947-0.950) but falls short for small ones (Fraxinus 0.887, Syringa 0.878, Liquidambar 0.922). Its bootstrap intervals are much wider (Platanus 0.53-0.78, Styphnolobium 0.81-1.00), because kept-set accuracy changes slowly with the cut-off. Use it for statements about a map class ("95% of mapped Platanus are right"), the per-crown rule for labelling individual crowns; for small genera prefer per-crown or report the interval. Both take `--targets`.
    - Small genera's realized accuracy can fall short of the target (Malus 0.88-0.91 at the 95% rule; few crowns).
    - Full-vector (Dirichlet) calibration with an "Other" class halves the error in genus shares within 1 km tiles (total variation 0.206 for hard labels, 0.194 raw probability sums, 0.097 calibrated sums) and reproduces citywide counts within ~1%, including "Other". Its penalty is weakly identified (folds chose 1e-7 to 1e-3).
    - Caveats: calibrated to the street-tree inventory's genus mix and other-genus share; yard and park trees and other cities need recalibration. "Correct" means agreeing with the inventory label.

## Queued next steps (agreed 2026-12-21; after the 10/7-day per-year check)

1. Adopt per-year 14-day features as the working default (10/7-day checked: no meaningful gain). **Done 2026-12-22:** `run_genus_classifier.py --design per-year-14` (default).
2. Find which years and seasons drive the per-year gains for Zelkova and Fraxinus (planting history vs phenology; see 15). **Done 2026-12-22:** phenology in specific years, not establishment.
3. Test dropping 2018 and leaving gaps missing rather than interpolating them. **Done 2026-12-22:** no meaningful difference (see 15).
4. Rerun the main classifier report (`run_genus_classifier.py`) with XGBoost so the baseline is comparable (see 17). **Done 2026-12-23:** `genus_classifier_xgboost/`.
