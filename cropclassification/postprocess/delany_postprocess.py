"""Run Delany prediction postprocessing and identify multi-crop parcels."""

import logging
from pathlib import Path

import geofileops as gfo
from osgeo import gdal

# Get a logger...
logger = logging.getLogger(__name__)


def run(
    parcel_prediction_path: Path,
    delany_prediction_path: Path,
    simplify_tolerance: float = 0,
    negative_buffer_distance: float = 5,
    minimum_parcel_area: float = 10,
) -> None:
    """Run postprocessing and mark the largest filtered overlaps per Delany feature.

    The filtered intersections receive ``max_area``: 1 for the largest
    intersection ratio in a group, 0 for other intersections, and NULL for
    groups with only one intersection. Tied largest ratios all receive 1.
    """
    if not parcel_prediction_path.exists():
        raise ValueError(
            f"Parcel prediction path does not exist: {parcel_prediction_path}"
        )
    if not delany_prediction_path.exists():
        raise ValueError(
            f"Delany prediction path does not exist: {delany_prediction_path}"
        )
    if minimum_parcel_area < 0:
        raise ValueError("minimum_parcel_area must be non-negative")

    # Clean the parcel coverage before simplifying shared boundaries.
    delany_prediction_parcel_clean_path = delany_prediction_path.with_stem(
        f"{delany_prediction_path.stem}_clean_coverage"
    )
    logger.info(
        f"Clean parcel coverage with GDAL: {delany_prediction_parcel_clean_path}"
    )
    if not delany_prediction_parcel_clean_path.exists():
        with gdal.alg.vector.clean_coverage(
            input=delany_prediction_path,
            output=delany_prediction_parcel_clean_path,
            # maximum_gap_width=1,
            # merge_strategie = "max-area",
            # snapping_distance=0,
            overwrite=True,
        ):
            pass

    # # Simplify the parcel geometries.
    delany_prediction_parcel_simplify_path = delany_prediction_path.with_stem(
        f"{delany_prediction_path.stem}_simplify_tolerance_{simplify_tolerance:g}"
    )
    logger.info(
        f"Simplify parcel coverage with GDAL using a tolerance "
        f"of {simplify_tolerance} source CRS units: "
        f"{delany_prediction_parcel_simplify_path}"
    )
    if not delany_prediction_parcel_simplify_path.exists():
        with gdal.alg.vector.simplify_coverage(
            input=delany_prediction_parcel_clean_path,
            output=delany_prediction_parcel_simplify_path,
            tolerance=simplify_tolerance,
            overwrite=True,
        ):
            pass

    # Add negative buffer to the delany prediction.
    delany_prediction_buffered_path = delany_prediction_path.with_stem(
        f"{delany_prediction_path.stem}_buf{negative_buffer_distance:g}m"
    )
    gfo.buffer(
        input_path=delany_prediction_parcel_simplify_path,
        output_path=delany_prediction_buffered_path,
        distance=-negative_buffer_distance,
        force=False,
    )

    # Add a column for the polygon area in the delany prediction.
    gfo.add_columns(
        path=delany_prediction_buffered_path,
        new_columns=[("area", gfo.DataType.REAL, "ST_Area(geom)")],
        force_update=False,
    )

    # Add a column for the polygon area in the parcel prediction.
    gfo.add_columns(
        path=parcel_prediction_path,
        new_columns=[("area", gfo.DataType.REAL, "ST_Area(geom)")],
        force_update=False,
    )

    # Compute the intersection between the parcel prediction and the delany prediction.
    intersection_path = delany_prediction_path.with_stem(
        f"{delany_prediction_path.stem}_intersection"
    )
    intersection_filtered_path = delany_prediction_path.with_stem(
        f"{delany_prediction_path.stem}_intersection_filtered_{minimum_parcel_area:g}a"
    )
    gfo.intersection(
        input1_path=parcel_prediction_path,
        input2_path=delany_prediction_buffered_path,
        output_path=intersection_path,
        input1_columns=[
            "classname_declared",
            "code_obj",
            "layer_id",
            "prc_id",
            "alv_nummer",
            "pred_consolidated",
        ],
        input1_columns_prefix="parcel_",
        input2_columns=["fid", "pred_consolidated", "area"],
        input2_columns_prefix="delany_",
        nb_parallel=8,
        force=False,
    )

    # Add a column for the intersection area in the intersection result.
    intersection_area = "ST_Area(geom)"
    gfo.add_columns(
        path=intersection_path,
        new_columns=[
            ("intersection_area", gfo.DataType.REAL, intersection_area),
            (
                "intersection_area_ratio",
                gfo.DataType.REAL,
                f"Round(({intersection_area} / delany_area),2)",
            ),
        ],
        force_update=False,
    )

    # Filter the intersection results to parcels above the minimum area threshold.
    gfo.select(
        input_path=intersection_path,
        output_path=intersection_filtered_path,
        sql_stmt=f"""
            SELECT {{geometrycolumn}}
                   {{columns_to_select_str}}
              FROM "{{input_layer}}" layer
             WHERE ST_Area({{geometrycolumn}})
                   > {minimum_parcel_area * 100}
            {{batch_filter}}
        """,
        nb_parallel=8,
        force=False,
    )

    overlap_with_neighbours_path = _calculate_overlap_with_neighbours(
        intersection_filtered_path, delany_prediction_buffered_path
    )

    # Dissolve the multi-crop intersection result to group by parcel identifiers.
    multi_crop_parcels_unflagged = delany_prediction_path.with_stem(
        f"{delany_prediction_path.stem}_multi_crop_parcels_unflagged"
    )
    multi_crop_parcels = delany_prediction_path.with_stem(
        f"{delany_prediction_path.stem}_multi_crop_parcels"
    )
    gfo.dissolve(
        input_path=intersection_filtered_path,
        output_path=multi_crop_parcels_unflagged,
        groupby_columns=["parcel_code_obj", "parcel_layer_id", "parcel_prc_id"],
        agg_columns={
            "columns": [
                {
                    "column": "delany_pred_consolidated",
                    "agg": "concat",
                    "as": "delany_pred_consolidated_list",
                    "distinct": True,
                },
                {
                    "column": "delany_pred_consolidated",
                    "agg": "count",
                    "as": "delany_pred_consolidated_count",
                    "distinct": True,
                },
            ]
        },
        explodecollections=False,
        where_post="delany_pred_consolidated_count >= 2",
        nb_parallel=8,
        force=False,
    )

    _add_overlap_flag(
        multi_crop_parcels_unflagged, overlap_with_neighbours_path, multi_crop_parcels
    )

    # Join the dissolved multi-crop parcels with the original parcel prediction
    # to enrich the parcel data with delany predictions.
    intersection_join = delany_prediction_path.with_stem(
        f"{delany_prediction_path.stem}_join"
    )
    gfo.join(
        input1_path=parcel_prediction_path,
        input2_path=multi_crop_parcels,
        output_path=intersection_join,
        input1_on=["code_obj", "layer_id", "prc_id"],
        input2_on=["parcel_code_obj", "parcel_layer_id", "parcel_prc_id"],
        input1_columns_prefix="",
        input2_columns=[
            "delany_pred_consolidated_list",
            "delany_pred_consolidated_count",
        ],
        input2_columns_prefix="",
        nb_parallel=8,
        force=False,
    )


def _calculate_overlap_with_neighbours(
    intersection_filtered_path: Path, delany_prediction_path: Path
) -> Path:
    """Calculate and write overlaps for ALV features."""
    layer_info = gfo.get_layerinfo(intersection_filtered_path)
    missing_columns = {"delany_fid", "intersection_area_ratio"} - set(
        layer_info.columns
    )
    if missing_columns:
        raise ValueError(
            f"Missing columns in {intersection_filtered_path}: "
            f"{', '.join(sorted(missing_columns))}"
        )
    layer = layer_info.name.replace('"', '""')
    fid = layer_info.fid_column.replace('"', '""')
    gfo.add_columns(
        path=intersection_filtered_path,
        new_columns=[("max_area", gfo.DataType.INTEGER)],
    )
    gfo.execute_sql(
        path=intersection_filtered_path,
        sql_stmt=f"""
            WITH ranked AS (
                SELECT "{fid}" AS feature_id,
                       COUNT(*) OVER (PARTITION BY delany_fid) AS group_size,
                       MAX(intersection_area_ratio) OVER (
                           PARTITION BY delany_fid
                       ) AS max_ratio
                  FROM "{layer}"
            )
            UPDATE "{layer}"
               SET max_area = CASE
                                  WHEN ranked.group_size = 1 THEN NULL
                                  WHEN "{layer}".intersection_area_ratio
                                       = ranked.max_ratio THEN 1
                                  ELSE 0
                              END
              FROM ranked
             WHERE ranked.feature_id = "{layer}"."{fid}"
        """,
    )
    overlap_with_neighbours_path = delany_prediction_path.with_stem(
        f"{delany_prediction_path.stem}_overlap_with_neighbours"
    )
    gfo.select(
        input_path=intersection_filtered_path,
        output_path=overlap_with_neighbours_path,
        sql_stmt="""
            SELECT {geometrycolumn}
                   {columns_to_select_str}
              FROM "{input_layer}" layer
             WHERE max_area = 0
            {batch_filter}
        """,
        nb_parallel=1,
        force=False,
    )
    return overlap_with_neighbours_path


def _add_overlap_flag(
    multi_crop_parcels_path: Path,
    overlap_max_path: Path,
    output_path: Path,
) -> None:
    """Recalculate intersection flags for all multi-crop parcels."""
    gfo.select_two_layers(
        input1_path=multi_crop_parcels_path,
        input2_path=overlap_max_path,
        output_path=output_path,
        sql_stmt="""
            SELECT layer1.{input1_geometrycolumn}
                   {layer1_columns_prefix_alias_str},
                   CASE WHEN EXISTS (
                       SELECT 1
                         FROM {input2_databasename}."rtree_{input2_layer}_{input2_geometrycolumn}" layer2tree
                         JOIN {input2_databasename}."{input2_layer}" layer2
                              ON layer2.rowid = layer2tree.id
                        WHERE layer2tree.minx <= ST_MaxX(layer1.{input1_geometrycolumn})
                          AND layer2tree.maxx >= ST_MinX(layer1.{input1_geometrycolumn})
                          AND layer2tree.miny <= ST_MaxY(layer1.{input1_geometrycolumn})
                          AND layer2tree.maxy >= ST_MinY(layer1.{input1_geometrycolumn})
                          AND ST_Intersects(
                              layer1.{input1_geometrycolumn},
                              layer2.{input2_geometrycolumn}
                          ) = 1
                   ) THEN 1 ELSE 0 END AS crop_from_neighbour
              FROM {input1_databasename}."{input1_layer}" layer1
             WHERE 1=1
            {batch_filter}
        """,
        input1_columns_prefix="",
        nb_parallel=8,
        force=True,
    )
