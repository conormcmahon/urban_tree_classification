"""Assemble labeled crowns with LiDAR crown metrics, crown size and PlanetScope features.

Joins four inputs, all produced elsewhere:
- crown labels (one row per crown polygon with its genus label, labeling
  stem tree_id and DBH, and match_type), from urban_lidar_processing's
  label_crowns.py;
- LiDAR crown metrics per polygon (the 35 Alonzo + Miller metrics and the
  LiDAR tile), from urban_lidar_processing's merge_crown_metrics.py;
- crown polygon geometry (area, equal-area diameter and centroid, in meters);
- PlanetScope features per stem tree id (build_planetscope_features.py).

PlanetScope features are joined on the labeling stem (tree_id), because
the current PlanetScope samples are taken at stem points, not crown
centroids. For merged same-genus polygons tree_id is the largest stem.
(See notes/open_issues.md.)

Output: one DataFrame row per labeled crown, plus a count of crowns kept at
each step (the funnel).
"""

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pyogrio
import pyproj
import shapely

# Match types (from urban_lidar_processing.crown_labels) usable as labels.
LABELED_MATCH_TYPES = ("single_stem", "dominant_stem", "same_genus_merged")

# Keep the fewest genera that together hold at least this share of labeled crowns.
COMMON_GENUS_COVERAGE = 0.85

# The 35 LiDAR crown metrics (Alonzo et al. 2014 + Miller et al. 2026).
LIDAR_FEATURE_GROUPS = {
    "Height": ["h_1", "height_max_m", "h_2", "h_3", "h_4", "h_5"],
    "Width": ["w_1", "w_2", "w_3", "w_4", "w_1_maxdist", "w_4_maxdist"],
    "Shape ratio": ["hw_rat_1", "hw_rat_2", "hw_rat_2_maxdist", "hw_rat_3", "hw_rat_4", "hw_rat_5", "hw_rat_6"],
    "Intensity": ["int_mean", "int_1", "int_2", "int_3", "int_4", "int_dist_1", "int_dist_2", "int_dist_3", "int_dist_4"],
    "Porosity/density": ["npts", "cp_1", "cp_2", "cp_3", "cp_3_maxdist", "cp_4", "cp_5"],
}
LIDAR_FEATURES = [feature for group in LIDAR_FEATURE_GROUPS.values() for feature in group]

SUMMER_NDVI_PREFIX = "summer_ndvi_"
SUMMER_NDVI_THRESHOLD = 0.3  # Miller et al. (after Thapa et al.): every year must exceed this.


def common_genera(labels, coverage=COMMON_GENUS_COVERAGE):
    """The fewest genera, most common first, covering `coverage` of labeled crowns."""
    genus_counts = labels.genus.value_counts()
    cumulative_share = genus_counts.cumsum() / genus_counts.sum()
    count = int((cumulative_share < coverage).sum()) + 1
    return genus_counts.index[:count].tolist()


def crs_meters_per_unit(crs):
    """Meters per horizontal unit of a projected CRS (e.g. 0.3048006 for US survey feet)."""
    crs = pyproj.CRS.from_user_input(crs)
    if not crs.is_projected:
        raise ValueError(f"Crown polygons must be in a projected CRS, not {crs.name}.")
    return crs.axis_info[0].unit_conversion_factor


def read_crown_geometry(polygon_path, polygon_id_field="OBJECTID"):
    """Crown area, equal-area diameter and centroid per polygon, in meters.

    Units come from the layer's CRS, so any projected CRS works (the
    Philadelphia UVM polygons are in US survey feet, EPSG:2272).

    Returns:
        DataFrame with polygon_id, crown_area_m2, crown_diameter_m and the
        centroid x_m, y_m (CRS coordinates scaled to meters; used to grid
        crowns into spatial tiles for cross-validation).
    """
    metadata, table = pyogrio.read_arrow(polygon_path, columns=[polygon_id_field])
    meters_per_unit = crs_meters_per_unit(metadata["crs"])
    geometry = shapely.from_wkb(table[metadata["geometry_name"] or "wkb_geometry"].to_numpy(zero_copy_only=False))
    area = shapely.area(geometry) * meters_per_unit**2
    centroids = shapely.centroid(geometry)
    return pd.DataFrame(
        {
            "polygon_id": table[polygon_id_field].to_numpy(),
            "crown_area_m2": area,
            "crown_diameter_m": 2.0 * np.sqrt(area / np.pi),
            "x_m": shapely.get_x(centroids) * meters_per_unit,
            "y_m": shapely.get_y(centroids) * meters_per_unit,
        }
    )


def passes_summer_ndvi(table, threshold=SUMMER_NDVI_THRESHOLD):
    """True where summer NDVI exceeds threshold in every year (missing years fail)."""
    ndvi = table.filter(like=SUMMER_NDVI_PREFIX)
    return (ndvi > threshold).all(axis=1)


def build_training_table(
    labels_path, metrics_path, polygon_path, planetscope_path, planetscope_columns, all_genera=False, summer_ndvi_filter=True
):
    """Labeled crowns of the common genera with all features.

    With all_genera and summer_ndvi_filter=False the same steps keep crowns
    of every genus and crowns failing the NDVI filter (for an expanded test
    set); the columns in_common_genera and passes_summer_ndvi flag them.

    Args:
        labels_path: crown labels parquet.
        metrics_path: LiDAR crown metrics parquet.
        polygon_path: crown polygon layer (for size and location).
        planetscope_path: per-tree PlanetScope features parquet (index treeid).
        planetscope_columns: PlanetScope feature columns to load (the summer
            NDVI columns are always loaded, for the filter).
        all_genera: keep crowns of every genus, not only the common genera.
        summer_ndvi_filter: drop crowns failing the summer NDVI filter.

    Returns:
        (table, genera, funnel): table has one row per crown that passes the
        summer NDVI filter and has every requested PlanetScope feature;
        genera is the common-genus list (most common first); funnel is a
        DataFrame of crowns kept after each step.
    """
    labels = pd.read_parquet(labels_path, columns=["polygon_id", "match_type", "genus", "tree_id", "dbh_cm"])
    labels = labels[labels.match_type.isin(LABELED_MATCH_TYPES) & labels.genus.notna()]
    genera = common_genera(labels)
    funnel = [("Labeled crowns (single, dominant, same-genus merged)", len(labels))]
    labels = labels.assign(in_common_genera=labels.genus.isin(genera))
    if not all_genera:
        labels = labels[labels.in_common_genera]
        funnel.append((f"In the {len(genera)} common genera", len(labels)))

    metrics = pd.read_parquet(metrics_path, columns=["polygon_id", "tile", *LIDAR_FEATURES])
    table = labels.merge(metrics, on="polygon_id", how="inner")
    funnel.append(("With LiDAR crown metrics", len(table)))
    table = table.merge(read_crown_geometry(polygon_path), on="polygon_id", how="left")

    ndvi_columns = [c for c in pq.read_schema(planetscope_path).names if c.startswith(SUMMER_NDVI_PREFIX)]
    planetscope = pd.read_parquet(planetscope_path, columns=[*ndvi_columns, *planetscope_columns])
    table = table.merge(planetscope, left_on="tree_id", right_index=True, how="inner")
    funnel.append(("With PlanetScope samples at the labeling stem", len(table)))

    table["passes_summer_ndvi"] = passes_summer_ndvi(table)
    if summer_ndvi_filter:
        table = table[table.passes_summer_ndvi]
        funnel.append(("Summer NDVI > 0.3 in every year 2018-2025", len(table)))
    table = table.dropna(subset=list(planetscope_columns))
    funnel.append(("Complete PlanetScope features", len(table)))

    funnel = pd.DataFrame(funnel, columns=["step", "crowns"])
    return table.reset_index(drop=True), genera, funnel
