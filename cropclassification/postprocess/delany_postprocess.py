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
    parcel_intersection_ratio: float = 0.5,
    nb_parallel: int = -1,
    force: bool = False,
) -> None:
    """Run the Delany prediction postprocessing workflow.

    Args:
        parcel_prediction_path (Path): Path to the parcel prediction file.
        delany_prediction_path (Path): Path to the Delany prediction file.
        simplify_tolerance (float, optional): Tolerance for simplifying Delany coverage.
        Defaults to 0.
        negative_buffer_distance (float, optional): Distance for negative buffer.
        Defaults to 5.
        minimum_parcel_area (float, optional): Minimum parcel area to consider.
        Defaults to 10.
        nb_parallel (int, optional): Number of parallel processes.
        Defaults to -1.
        force (bool, optional): Force reprocessing even if outputs exist.
        Defaults to False.
        parcel_intersection_ratio (float, optional): The non-largest intersection
        must cover more than this fraction of the buffered Delany polygon to flag a
        crop as coming from a neighbour. Must be between 0 and 1. Defaults to 0.6.
        Changing this value requires force=True when outputs already exist.

    Raises:
        ValueError: If input paths or parameters are invalid.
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
    _validate_neighbour_intersection_threshold(parcel_intersection_ratio)

    # Prepare Delany coverage by cleaning and simplifying shared boundaries.
    delany_prediction_parcel_simplify_path = _prepare_delany_coverage(
        delany_prediction_path, simplify_tolerance
    )

    # Buffer the simplified Delany prediction to account for negative buffer distance.
    delany_prediction_buffered_path = _buffer_delany_prediction(
        delany_prediction_parcel_simplify_path,
        delany_prediction_path,
        negative_buffer_distance,
        force=force,
    )

    # Intersect the parcel prediction with the buffered Delany prediction.
    intersection_path = _intersect_predictions(
        parcel_prediction_path,
        delany_prediction_path,
        delany_prediction_buffered_path,
        minimum_parcel_area,
        nb_parallel=nb_parallel,
        force=force,
    )

    # Evaluate intersections with neighboring parcels to identify overlaps.
    neighbours_intersections_path = _evaluate_neighbours_intersections(
        intersection_path,
        parcel_intersection_ratio=parcel_intersection_ratio,
    )

    # Add overlap flag to the multi-crop parcels based on neighbours intersections.
    multi_crop_parcels = _add_overlap_flag(
        intersection_path,
        neighbours_intersections_path,
        delany_prediction_path,
        nb_parallel=nb_parallel,
        force=force,
    )

    # Join the multi-crop parcels with the original parcel prediction
    # to enrich the parcel data.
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
            "possible_crop_from_neighbour",
        ],
        input2_columns_prefix="",
        nb_parallel=nb_parallel,
        force=force,
    )


def _prepare_delany_coverage(
    delany_prediction_path: Path,
    simplify_tolerance: float,
) -> Path:
    """Clean and simplify the Delany coverage."""
    clean_path = delany_prediction_path.with_stem(
        f"{delany_prediction_path.stem}_clean_coverage"
    )
    if not clean_path.exists():
        logger.info("Clean Delany coverage with GDAL: %s", clean_path)
        with gdal.alg.vector.clean_coverage(
            input=delany_prediction_path,
            output=clean_path,
            overwrite=True,
        ):
            pass

    simplify_path = delany_prediction_path.with_stem(
        f"{delany_prediction_path.stem}_simplify_tolerance_{simplify_tolerance:g}"
    )
    if not simplify_path.exists():
        logger.info(
            "Simplify Delany coverage with GDAL at tolerance %s source CRS units: %s",
            simplify_tolerance,
            simplify_path,
        )
        with gdal.alg.vector.simplify_coverage(
            input=clean_path,
            output=simplify_path,
            tolerance=simplify_tolerance,
            overwrite=True,
        ):
            pass
    return simplify_path


def _buffer_delany_prediction(
    simplified_path: Path,
    delany_prediction_path: Path,
    negative_buffer_distance: float,
    force: bool = False,
) -> Path:
    """Buffer the simplified Delany prediction and add its polygon area."""
    buffered_path = delany_prediction_path.with_stem(
        f"{delany_prediction_path.stem}_buf{negative_buffer_distance:g}m"
    )
    gfo.buffer(
        input_path=simplified_path,
        output_path=buffered_path,
        distance=-negative_buffer_distance,
        force=force,
    )
    gfo.add_columns(
        path=buffered_path,
        new_columns=[("area", gfo.DataType.REAL, "ST_Area(geom)")],
        force_update=True,
    )
    return buffered_path


def _intersect_predictions(
    parcel_prediction_path: Path,
    delany_prediction_path: Path,
    delany_prediction_buffered_path: Path,
    minimum_parcel_area: float,
    nb_parallel: int = -1,
    force: bool = False,
) -> Path:
    """Intersect the parcel prediction.

    with the buffered Delany prediction and add area and crop comparison columns.
    """
    intersection_path = delany_prediction_path.with_stem(
        f"{delany_prediction_path.stem}_intersection"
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
        input2_columns=[
            "fid",
            "pred_consolidated",
            "area",
        ],
        input2_columns_prefix="delany_",
        where_post=f"ST_Area(geom) > {minimum_parcel_area * 100}",
        nb_parallel=nb_parallel,
        force=force,
    )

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
            (
                "crop_declared_matches_detected",
                gfo.DataType.REAL,
                "parcel_classname_declared  ==  delany_pred_consolidated",
            ),
        ],
        force_update=True,
    )
    return intersection_path


def _evaluate_neighbours_intersections(
    intersection_path: Path,
    parcel_intersection_ratio: float,
) -> Path:
    """Evaluate intersections with neighboring parcels to identify overlaps."""
    layer_info = gfo.get_layerinfo(intersection_path)
    missing_columns = {"delany_fid", "intersection_area_ratio"} - set(
        layer_info.columns
    )
    if missing_columns:
        raise ValueError(
            f"Missing columns in {intersection_path}: "
            f"{', '.join(sorted(missing_columns))}"
        )
    neighbours_intersections_path = intersection_path
    output_layer_info = gfo.get_layerinfo(neighbours_intersections_path)
    layer = output_layer_info.name.replace('"', '""')
    fid = output_layer_info.fid_column.replace('"', '""')
    gfo.add_columns(
        path=neighbours_intersections_path,
        new_columns=[
            ("possible_crop_from_neighbour", gfo.DataType.INTEGER),
        ],
        force_update=True,
    )
    gfo.execute_sql(
        path=neighbours_intersections_path,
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
               SET possible_crop_from_neighbour = CASE
                                  WHEN ranked.group_size = 1 THEN NULL
                                  WHEN "{layer}".intersection_area_ratio
                                       = ranked.max_ratio THEN 0
                                  WHEN "{layer}".intersection_area_ratio
                                       > {parcel_intersection_ratio!r} THEN 1
                              END
              FROM ranked
             WHERE ranked.feature_id = "{layer}"."{fid}"
        """,
    )
    return neighbours_intersections_path


def _validate_neighbour_intersection_threshold(threshold: float) -> None:
    if not 0 <= threshold <= 1:
        raise ValueError("neighbour_intersection_threshold must be between 0 and 1")


def _add_overlap_flag(
    intersection_path: Path,
    neighbours_intersections_path: Path,
    delany_prediction_path: Path,
    nb_parallel: int = -1,
    force: bool = False,
) -> Path:
    """Flag multi-crop parcels intersecting a non-largest Delany intersection.

    The intersection must cover more than neighbour_intersection_threshold
      of the buffered Delany polygon.
    """
    multi_crop_parcels_path = delany_prediction_path.with_stem(
        f"{delany_prediction_path.stem}_multi_crop_parcels_unflagged"
    )
    output_path = delany_prediction_path.with_stem(
        f"{delany_prediction_path.stem}_multi_crop_parcels"
    )
    gfo.dissolve(
        input_path=intersection_path,
        output_path=multi_crop_parcels_path,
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
        nb_parallel=nb_parallel,
        force=force,
    )
    gfo.select_two_layers(
        input1_path=multi_crop_parcels_path,
        input2_path=neighbours_intersections_path,
        output_path=output_path,
        sql_stmt="""
            SELECT layer1.{input1_geometrycolumn}
                {layer1_columns_prefix_alias_str},
                CASE WHEN EXISTS (
                    SELECT 1
                    FROM {input2_databasename}."rtree_{input2_layer}_{input2_geometrycolumn}"
                        layer2tree
                        JOIN {input2_databasename}."{input2_layer}" layer2
                            ON layer2.rowid = layer2tree.id
                    WHERE layer2tree.minx <= ST_MaxX(layer1.{input1_geometrycolumn})
                        AND layer2tree.maxx >= ST_MinX(layer1.{input1_geometrycolumn})
                        AND layer2tree.miny <= ST_MaxY(layer1.{input1_geometrycolumn})
                        AND layer2tree.maxy >= ST_MinY(layer1.{input1_geometrycolumn})
                        AND layer2.delany_area > 0
                        AND layer2.possible_crop_from_neighbour = 1
                        AND ST_Intersects(
                            layer1.{input1_geometrycolumn},
                            layer2.{input2_geometrycolumn}
                        ) = 1
                ) THEN 1 ELSE 0 END AS possible_crop_from_neighbour
            FROM {input1_databasename}."{input1_layer}" layer1
            WHERE 1=1
            {batch_filter}
        """,
        input1_columns_prefix="",
        nb_parallel=nb_parallel,
        force=force,
    )
    return output_path
