from contextlib import nullcontext
from types import SimpleNamespace

import geofileops as gfo
import geopandas as gpd
import pytest
from shapely.geometry import box

from cropclassification.postprocess import delany_postprocess


def test_prepare_delany_coverage_cleans_and_simplifies_with_expected_paths(
    tmp_path, monkeypatch
):
    delany_path = tmp_path / "delany.gpkg"
    calls = []

    def clean_coverage(**kwargs):
        calls.append(("clean_coverage", kwargs))
        return nullcontext()

    def simplify_coverage(**kwargs):
        calls.append(("simplify_coverage", kwargs))
        return nullcontext()

    monkeypatch.setattr(
        delany_postprocess,
        "gdal",
        SimpleNamespace(
            alg=SimpleNamespace(
                vector=SimpleNamespace(
                    clean_coverage=clean_coverage,
                    simplify_coverage=simplify_coverage,
                )
            )
        ),
    )

    result = delany_postprocess._prepare_delany_coverage(
        delany_path, simplify_tolerance=1.25
    )

    clean_path = tmp_path / "delany_clean_coverage.gpkg"
    simplify_path = tmp_path / "delany_simplify_tolerance_1.25.gpkg"
    assert result == simplify_path
    assert calls == [
        (
            "clean_coverage",
            {
                "input": delany_path,
                "output": clean_path,
                "overwrite": True,
            },
        ),
        (
            "simplify_coverage",
            {
                "input": clean_path,
                "output": simplify_path,
                "tolerance": 1.25,
                "overwrite": True,
            },
        ),
    ]


@pytest.mark.parametrize(
    "minimum_parcel_area,parcel_intersection_ratio,error",
    [
        (-1, 0.5, "minimum_parcel_area"),
        (0, -0.01, "neighbour_intersection_threshold"),
        (0, 1.01, "neighbour_intersection_threshold"),
        (0, float("nan"), "neighbour_intersection_threshold"),
    ],
)
def test_run_rejects_invalid_parameters(
    tmp_path, minimum_parcel_area, parcel_intersection_ratio, error
):
    parcels_path = tmp_path / "parcels.gpkg"
    delany_path = tmp_path / "delany.gpkg"
    parcels_path.touch()
    delany_path.touch()

    with pytest.raises(ValueError, match=error):
        delany_postprocess.run(
            parcels_path,
            delany_path,
            minimum_parcel_area=minimum_parcel_area,
            parcel_intersection_ratio=parcel_intersection_ratio,
        )


@pytest.mark.parametrize("threshold", [0, 0.5, 1])
def test_validate_neighbour_intersection_threshold_accepts_values_in_range(threshold):
    assert (
        delany_postprocess._validate_neighbour_intersection_threshold(threshold)
        is None
    )


@pytest.mark.parametrize("threshold", [-0.01, 1.01, float("nan")])
def test_validate_neighbour_intersection_threshold_rejects_values_out_of_range(
    threshold,
):
    with pytest.raises(
        ValueError, match="neighbour_intersection_threshold must be between 0 and 1"
    ):
        delany_postprocess._validate_neighbour_intersection_threshold(threshold)


def test_run_rejects_missing_input_paths(tmp_path):
    parcels_path = tmp_path / "missing_parcels.gpkg"
    delany_path = tmp_path / "missing_delany.gpkg"

    with pytest.raises(ValueError, match="Parcel prediction path does not exist"):
        delany_postprocess.run(parcels_path, delany_path)

    parcels_path.touch()
    with pytest.raises(ValueError, match="Delany prediction path does not exist"):
        delany_postprocess.run(parcels_path, delany_path)


def test_buffer_delany_prediction_forwards_buffer_and_area_options(
    tmp_path, monkeypatch
):
    simplified_path = tmp_path / "simplified.gpkg"
    delany_path = tmp_path / "delany.gpkg"
    calls = []
    monkeypatch.setattr(
        gfo, "buffer", lambda **kwargs: calls.append(("buffer", kwargs))
    )
    monkeypatch.setattr(
        gfo, "add_columns", lambda **kwargs: calls.append(("add_columns", kwargs))
    )

    result = delany_postprocess._buffer_delany_prediction(
        simplified_path, delany_path, negative_buffer_distance=2.5, force=True
    )

    buffered_path = tmp_path / "delany_buf2.5m.gpkg"
    assert result == buffered_path
    assert calls == [
        (
            "buffer",
            {
                "input_path": simplified_path,
                "output_path": buffered_path,
                "distance": -2.5,
                "force": True,
            },
        ),
        (
            "add_columns",
            {
                "path": buffered_path,
                "new_columns": [("area", gfo.DataType.REAL, "ST_Area(geom)")],
                "force_update": True,
            },
        ),
    ]


def test_intersect_predictions_forwards_area_filter_and_columns(tmp_path, monkeypatch):
    parcels_path = tmp_path / "parcels.gpkg"
    delany_path = tmp_path / "delany.gpkg"
    buffered_path = tmp_path / "delany_buffered.gpkg"
    calls = []
    monkeypatch.setattr(gfo, "intersection", lambda **kwargs: calls.append(kwargs))
    monkeypatch.setattr(gfo, "add_columns", lambda **kwargs: calls.append(kwargs))

    result = delany_postprocess._intersect_predictions(
        parcels_path,
        delany_path,
        buffered_path,
        minimum_parcel_area=12.5,
        nb_parallel=3,
        force=True,
    )

    intersection_path = tmp_path / "delany_intersection.gpkg"
    assert result == intersection_path
    assert calls[0]["input1_path"] == parcels_path
    assert calls[0]["input2_path"] == buffered_path
    assert calls[0]["output_path"] == intersection_path
    assert calls[0]["input1_columns"] == [
        "classname_declared",
        "code_obj",
        "layer_id",
        "prc_id",
        "alv_nummer",
        "pred_consolidated",
    ]
    assert calls[0]["input2_columns"] == ["fid", "pred_consolidated", "area"]
    assert calls[0]["where_post"] == "ST_Area(geom) > 1250.0"
    assert calls[0]["nb_parallel"] == 3
    assert calls[0]["force"] is True
    assert calls[1]["path"] == intersection_path
    assert [column[0] for column in calls[1]["new_columns"]] == [
        "intersection_area",
        "intersection_area_ratio",
        "crop_declared_matches_detected",
    ]


def test_evaluate_neighbours_intersections_marks_qualifying_nonlargest_rows(
    tmp_path,
):
    intersection_path = tmp_path / "intersections.gpkg"
    gpd.GeoDataFrame(
        {
            "delany_fid": [1, 1, 1, 2],
            "intersection_area_ratio": [0.6, 0.8, 0.1, 0.9],
        },
        geometry=[box(i, 0, i + 1, 1) for i in range(4)],
        crs="EPSG:31370",
    ).to_file(intersection_path)

    result_path = delany_postprocess._evaluate_neighbours_intersections(
        intersection_path, parcel_intersection_ratio=0.5
    )

    assert result_path == intersection_path
    result = gfo.read_file(result_path)
    flags = result["possible_crop_from_neighbour"]
    assert flags.iloc[:2].tolist() == [1, 0]
    assert flags.iloc[2:].isna().all()


def test_evaluate_neighbours_intersections_rejects_missing_columns_without_changes(
    tmp_path,
):
    intersection_path = tmp_path / "intersections.gpkg"
    gpd.GeoDataFrame(
        {"delany_fid": [1]},
        geometry=[box(0, 0, 1, 1)],
        crs="EPSG:31370",
    ).to_file(intersection_path)

    with pytest.raises(ValueError, match="intersection_area_ratio"):
        delany_postprocess._evaluate_neighbours_intersections(
            intersection_path, parcel_intersection_ratio=0.5
        )

    assert "possible_crop_from_neighbour" not in gfo.read_file(intersection_path)


def test_add_overlap_flag_dissolves_multi_crop_parcels_and_forwards_options(
    tmp_path, monkeypatch
):
    calls = []
    monkeypatch.setattr(
        gfo, "dissolve", lambda **kwargs: calls.append(("dissolve", kwargs))
    )
    monkeypatch.setattr(
        gfo, "select_two_layers", lambda **kwargs: calls.append(("select", kwargs))
    )
    intersections_path = tmp_path / "intersections.gpkg"
    neighbors_path = tmp_path / "neighbors.gpkg"
    delany_path = tmp_path / "delany.gpkg"

    result = delany_postprocess._add_overlap_flag(
        intersections_path,
        neighbors_path,
        delany_path,
        nb_parallel=2,
        force=True,
    )

    dissolved_path = tmp_path / "delany_multi_crop_parcels_unflagged.gpkg"
    assert result == tmp_path / "delany_multi_crop_parcels.gpkg"
    dissolve_call = calls[0][1]
    assert dissolve_call["input_path"] == intersections_path
    assert dissolve_call["output_path"] == dissolved_path
    assert dissolve_call["where_post"] == "delany_pred_consolidated_count >= 2"
    assert dissolve_call["nb_parallel"] == 2
    assert dissolve_call["force"] is True
    select_call = calls[1][1]
    assert select_call["input1_path"] == dissolved_path
    assert select_call["input2_path"] == neighbors_path
    assert select_call["output_path"] == result
    assert select_call["nb_parallel"] == 2
    assert select_call["force"] is True
