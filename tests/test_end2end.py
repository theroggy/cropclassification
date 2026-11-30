import shutil
from datetime import datetime

import geofileops as gfo
import pytest
from pandas.api.types import is_numeric_dtype

from cropclassification import taskrunner
from cropclassification.helpers import pandas_helper as pdh
from cropclassification.util.zonal_stats_bulk._zonal_stats_bulk_pyqgis import HAS_QGIS
from tests import test_helper


@pytest.mark.parametrize(
    "markertype, exp_nb_periodic_parcels", [("ONBEDEKT_NA_ZOMER", 4)]
)
def test_cover(tmp_path, markertype, exp_nb_periodic_parcels):
    """Test running the cover task with all COVER marker types."""
    if not HAS_QGIS:
        pytest.skip("QGIS is needed for timeseries calculation, but is not available.")

    markers_dir = tmp_path / test_helper.SampleData.markers_dir.name
    shutil.copytree(test_helper.SampleData.markers_dir, markers_dir)

    # Create configparser and read task file!
    tasks_dir = markers_dir / "_tasks"
    ignore_dir = tasks_dir / "ignore"
    task_ini = "task_test_calc_cover.ini"

    shutil.copy(src=ignore_dir / task_ini, dst=tasks_dir / task_ini)

    taskrunner.run_tasks(
        tasksdir=tasks_dir, config_overrules=[f"marker.markertype={markertype}"]
    )

    run_dir = (
        markers_dir / f"2024_{markertype}/Run_{datetime.now().strftime('%Y-%m-%d')}_001"
    )
    assert run_dir.exists()

    # Check the result
    output_path = run_dir / f"{markertype}_{datetime.now().strftime('%Y-%m-%d')}.sqlite"
    assert output_path.exists()
    df = pdh.read_file(output_path)
    assert len(df) == exp_nb_periodic_parcels


@pytest.mark.parametrize(
    "balancing_strategy, cross_pred_models",
    [
        ("BALANCING_STRATEGY_MEDIUM", 0),
        ("BALANCING_STRATEGY_MEDIUM2", 0),
        ("BALANCING_STRATEGY_PROPORTIONAL_GROUPS", 2),
        ("BALANCING_STRATEGY_UPPER_LIMIT", 0),
        ("BALANCING_STRATEGY_EQUAL", 0),
    ],
)
def test_cropclass(tmp_path, balancing_strategy, cross_pred_models):
    """Test running the calc_cropclass task for marker CROPGROUP.

    The different balancing strategies are tested as well.
    """
    if not HAS_QGIS:
        pytest.skip("QGIS is needed for timeseries calculation, but is not available.")

    markers_dir = tmp_path / test_helper.SampleData.markers_dir.name
    shutil.copytree(test_helper.SampleData.markers_dir, markers_dir)

    # Create configparser and read task file!
    tasks_dir = markers_dir / "_tasks"
    ignore_dir = tasks_dir / "ignore"
    task_ini = "task_test_calc_cropclass.ini"

    shutil.copy(src=ignore_dir / task_ini, dst=tasks_dir / task_ini)

    taskrunner.run_tasks(
        tasksdir=tasks_dir,
        config_overrules=[
            f"marker.balancing_strategy={balancing_strategy}",
            f"classifier.cross_pred_models={cross_pred_models}",
            "preprocess.min_parcels_in_class=1",
        ],
    )

    today_str = datetime.now().strftime("%Y-%m-%d")
    run_dir = markers_dir / f"2024_CROPGROUP/Run_{today_str}_001"
    assert run_dir.exists()
    base_stem = "Prc_BEFL_2023_2023-07-24_bufm5_weekly_predict_all"
    assert (run_dir / f"{base_stem}.gpkg").exists()
    assert (run_dir / f"{base_stem}.sqlite_accuracy_report.html").exists()
    details_gpgk_path = (
        run_dir
        / f"{base_stem}.sqlite_accuracy_report.txt_groundtruth_pred_quality_details.gpkg"  # noqa: E501
    )
    assert details_gpgk_path.exists()

    df_predict = gfo.read_file(path=details_gpgk_path)
    assert is_numeric_dtype(df_predict["LAYER_ID"].dtype)
    assert is_numeric_dtype(df_predict["PRC_ID"].dtype)
    assert is_numeric_dtype(df_predict["pixcount"].dtype)
    assert is_numeric_dtype(df_predict["pred1_prob"].dtype)
    assert is_numeric_dtype(df_predict["pred2_prob"].dtype)
    assert is_numeric_dtype(df_predict["pred3_prob"].dtype)

    if cross_pred_models <= 1:
        assert (run_dir / "marker_01_randomforest.keras").exists()
    else:
        for model_id in range(cross_pred_models):
            assert (run_dir / f"cross_pred_model_{model_id}").exists()


def test_calc_delany_parcels(tmp_path):
    """Test running the calc_delany_parcels task for marker CROPGROUP."""
    if not HAS_QGIS:
        pytest.skip("QGIS is needed for timeseries calculation, but is not available.")

    markers_dir = tmp_path / test_helper.SampleData.markers_dir.name
    shutil.copytree(test_helper.SampleData.markers_dir, markers_dir)

    tasks_dir = markers_dir / "_tasks"
    ignore_dir = tasks_dir / "ignore"
    cropclass_task_ini = "task_test_calc_cropclass.ini"
    cropclass_task_path = tasks_dir / cropclass_task_ini
    shutil.copy(src=ignore_dir / cropclass_task_ini, dst=cropclass_task_path)

    taskrunner.run_tasks(
        tasksdir=tasks_dir,
        config_overrules=["preprocess.min_parcels_in_class=1"],
    )

    marker_dir = markers_dir / "2026_CROPGROUP"
    run_dirs = sorted(marker_dir.glob("Run_*"))
    assert len(run_dirs) == 1
    model_dir = run_dirs[0]
    assert (model_dir / "marker_01_randomforest.keras").exists()

    cropclass_task_path.unlink()
    delany_task_ini = "task_test_calc_delany_parcels.ini"
    shutil.copy(src=ignore_dir / delany_task_ini, dst=tasks_dir / delany_task_ini)
    model_dir_relativepath = model_dir.relative_to(markers_dir).as_posix()
    taskrunner.run_tasks(
        tasksdir=tasks_dir,
        config_overrules=[
            f"calc_marker_params.input_model_to_use_relativepath={model_dir_relativepath}"
        ],
    )

    run_dirs = sorted(marker_dir.glob("Run_*"))
    assert len(run_dirs) == 2
    run_dir = run_dirs[1]
    base_stem = "Prc_BEFL_2023_2023-07-24_bufm5_weekly_predict_all"
    assert (run_dir / f"{base_stem}.gpkg").exists()
    assert (run_dir / f"{base_stem}_join.gpkg").exists()


def test_task_calc_periodic_mosaic(tmp_path):
    markers_dir = tmp_path / test_helper.SampleData.markers_dir.name
    shutil.copytree(test_helper.SampleData.markers_dir, markers_dir)
    # Create configparser and read task file!
    tasks_dir = markers_dir / "_tasks"
    ignore_dir = tasks_dir / "ignore"
    task_ini = "task_test_calc_periodic_mosaic.ini"

    shutil.copy(src=ignore_dir / task_ini, dst=tasks_dir / task_ini)

    taskrunner.run_tasks(tasksdir=tasks_dir)

    # Check if a log file was written
    log_dir = markers_dir / "log"
    assert log_dir.exists()
    assert len(list(log_dir.glob("*.log"))) == 1
