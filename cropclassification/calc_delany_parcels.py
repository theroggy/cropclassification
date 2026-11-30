"""Run a crop classification."""

import logging
import os
import shutil
import tempfile
from datetime import datetime
from pathlib import Path

# Import geofilops here already, if tensorflow is loaded first leads to dll load errors
import geofileops as gfo
import pyproj
import shapely

from cropclassification.helpers import config_helper as conf
from cropclassification.helpers import dir_helper, log_helper
from cropclassification.helpers import model_helper as mh
from cropclassification.postprocess import (
    classification_postprocess as class_post,
)
from cropclassification.postprocess import (
    delany_postprocess,
)
from cropclassification.predict import classification
from cropclassification.preprocess import _timeseries_helper as ts_helper
from cropclassification.preprocess import prepare_input
from cropclassification.preprocess import timeseries as ts


def _find_parcel_prediction_file(model_dir: Path, geofile_ext: str) -> Path:
    """Find the weekly prediction GeoPackage in the model directory."""
    prediction_paths = sorted(model_dir.glob(f"*weekly_predict_all{geofile_ext}"))
    if not prediction_paths:
        raise FileNotFoundError(
            f"No weekly prediction file found in {model_dir} "
            f"with extension {geofile_ext}"
        )
    if len(prediction_paths) > 1:
        raise ValueError(
            f"Multiple weekly prediction files found in {model_dir}: {prediction_paths}"
        )
    return prediction_paths[0]


def run_predict_parcels(
    config_paths: list[Path],
    default_basedir: Path,
    config_overrules: list[str] | None = None,
) -> None:
    """Runs a crop classification marker using the setting in the config_paths.

    Args:
        config_paths (List[Path]): the config files to load
        default_basedir (Path): the dir to resolve relative paths in the config
            file to.
        config_overrules (List[str], optional): list of config options that will
            overrule other ways to supply configuration. They should be specified as a
            list of "<section>.<parameter>=<value>" strings. Defaults to [].
    """
    # Read the configuration files
    conf.read_config(
        config_paths, default_basedir=default_basedir, overrules=config_overrules
    )

    # Create run dir to be used for the results
    reuse_last_run_dir = conf.calc_marker_params.getboolean("reuse_last_run_dir")
    reuse_last_run_dir_config = conf.calc_marker_params.getboolean(
        "reuse_last_run_dir_config"
    )
    run_dir = dir_helper.create_run_dir(
        conf.paths.getpath("marker_dir"), reuse_last_run_dir
    )

    # Main initialisation of the logging
    log_level = conf.general.get("log_level")
    logger = log_helper.main_log_init(run_dir, __name__, log_level)
    logger.info(f"Run dir with reuse_last_run_dir: {reuse_last_run_dir}, {run_dir}")
    logger.info(f"Config used: \n{conf.pformat_config()}")

    # If running in conda, export the environment
    conda_env = os.environ.get("CONDA_DEFAULT_ENV")
    if conda_env is not None:
        environment_yml_path = run_dir / f"{Path(conda_env).name}.yml"
        logger.info(f"Export conda environment used to {environment_yml_path}")
        os.system(f"conda env export > {environment_yml_path}")

    # If the config needs to be reused as well, load it, else write it
    config_used_path = run_dir / "config_used.ini"
    if (
        reuse_last_run_dir
        and reuse_last_run_dir_config
        and run_dir.exists()
        and config_used_path.exists()
    ):
        config_paths.append(config_used_path)
        logger.info(f"Run dir config needs to be reused, so {config_paths}")
        conf.read_config(
            config_paths=config_paths,
            default_basedir=default_basedir,
            overrules=config_overrules,
        )
        logger.info(
            "Write new config_used.ini, because some parameters might have been added"
        )
        with config_used_path.open("w") as config_used_file:
            conf.config.write(config_used_file)
    else:
        # Copy the config files to a config dir for later notice
        configfiles_used_dir = run_dir / "configfiles_used"
        if configfiles_used_dir.exists():
            configfiles_used = sorted(configfiles_used_dir.glob("*.ini"))
            conf.read_config(
                config_paths=configfiles_used,
                default_basedir=default_basedir,
                overrules=config_overrules,
            )
        else:
            configfiles_used_dir.mkdir(parents=True)
            for idx, config_path in enumerate(config_paths):
                # Prepend with idx so the order of config files is retained...
                dst = configfiles_used_dir / f"{idx}_{config_path.name}"
                shutil.copyfile(config_path, dst)

            # Write the resolved complete config, so it can be reused
            logger.info("Write config_used.ini, so it can be reused later on")
            with config_used_path.open("w") as config_used_file:
                conf.config.write(config_used_file)

    # Read the info about the run
    input_parcel_filename = conf.calc_marker_params.getpath("input_parcel_filename")
    input_parcel_filetype = conf.calc_marker_params["input_parcel_filetype"]
    input_model_to_use_relativepath = conf.calc_marker_params.getpath(
        "input_model_to_use_relativepath"
    )

    # Prepare input paths
    if input_model_to_use_relativepath is None:
        raise ValueError(
            "predict_parcels requires input_model_to_use_relativepath; "
            "model training is not performed by this action"
        )
    model_dir = conf.paths.getpath("model_dir") / input_model_to_use_relativepath

    # Check if a model exists already
    input_model_to_use_path = None
    if model_dir is not None:
        best_model = mh.get_best_model(model_dir, acc_metric_mode="min")
        if best_model is not None:
            input_model_to_use_path = best_model["path"]

    if input_model_to_use_path is None:
        raise ValueError(f"No trained model found in {model_dir}")

    if not input_model_to_use_path.exists():
        raise ValueError(
            "Input file input_model_to_use_path doesn't exist: "
            f"{input_model_to_use_path}"
        )

    input_dir = conf.paths.getpath("input_dir")
    input_parcel_path = input_dir / input_parcel_filename

    # Check if the necessary input files exist...
    for path in [input_parcel_path]:
        if path is not None and not path.exists():
            message = f"Input file doesn't exist, so STOP: {path}"
            logger.critical(message)
            raise ValueError(message)

    # Get some general config
    data_ext = conf.general["data_ext"]
    output_ext = conf.general["output_ext"]
    geofile_ext = conf.general["geofile_ext"]

    # -------------------------------------------------------------
    # The real work
    # -------------------------------------------------------------
    # STEP 1: prepare parcel data for classification and image data extraction
    # -------------------------------------------------------------

    # Prepare the input data for optimal image data extraction:
    #    1) apply a negative buffer on the parcel to evade mixels
    #    2) remove features that became null because of buffer
    input_preprocessed_dir = conf.paths.getpath("input_preprocessed_dir")
    input_preprocessed_dir.mkdir(parents=True, exist_ok=True)

    info = gfo.get_layerinfo(input_parcel_path)
    # Get the CRS of the input parcel data and compare it with the ROI CRS.
    # Reproject if necessary.
    roi_crs = pyproj.CRS.from_user_input(conf.roi.get("roi_crs"))
    if info.crs is None:
        raise ValueError(f"Input parcel file has no CRS: {input_parcel_path}")
    if not info.crs.equals(roi_crs):
        backup_parcel_path = input_parcel_path.with_stem(
            f"{input_parcel_path.stem}_backup"
        )
        gfo.copy(src=input_parcel_path, dst=backup_parcel_path)
        gfo.copy_layer(
            src=backup_parcel_path,
            dst=input_parcel_path,
            dst_crs=roi_crs.to_string(),
            reproject=True,
            force=True,
        )
        logger.info(f"Reproject parcel data to ROI CRS: {input_parcel_path}")
    else:
        logger.info(f"Parcel data already in ROI CRS: {input_parcel_path}")

    # Clip the input parcel data to the region of interest (ROI) bounds.
    roi_bounds = conf.roi.getlistfloat("roi_bounds")
    roi_minx, roi_miny, roi_maxx, roi_maxy = roi_bounds
    if not shapely.box(*info.total_bounds).within(shapely.box(*roi_bounds)):
        temp_parcel_clip_path = (
            Path(tempfile.mkdtemp()) / f"{input_parcel_path.stem}_clip{geofile_ext}"
        )
        gfo.clip_by_geometry(
            input_path=input_parcel_path,
            output_path=temp_parcel_clip_path,
            clip_geometry=(roi_minx, roi_miny, roi_maxx, roi_maxy),
        )
        gfo.copy(src=temp_parcel_clip_path, dst=input_parcel_path)
        # TODO: use gfo.export_by_location instead of gfo.clip_by_geometry
        logger.info(
            f"Clip parcel coverage to configured ROI bounds {roi_bounds}: "
            f"{input_parcel_path}"
        )
    else:
        logger.info(
            f"Parcel coverage is within ROI bounds, no clipping needed: "
            f"{input_parcel_path}"
        )

    buffer = conf.timeseries.getfloat("buffer")
    input_parcel_nogeo_path = (
        input_preprocessed_dir / f"{input_parcel_filename.stem}{data_ext}"
    )
    imagedata_input_parcel_filename = (
        f"{input_parcel_filename.stem}_bufm{buffer:g}{geofile_ext}"
    )
    imagedata_input_parcel_path = (
        input_preprocessed_dir / imagedata_input_parcel_filename
    )

    ts_helper.prepare_input(
        input_parcel_path=input_parcel_path
        if info.crs.equals(roi_crs)
        else backup_parcel_path,
        output_imagedata_parcel_input_path=imagedata_input_parcel_path,
        output_parcel_nogeo_path=input_parcel_nogeo_path,
    )

    # STEP 2: Get the timeseries data needed for the classification
    # -------------------------------------------------------------
    # Get the time series data (eg. S1, S2,...) to be used for the classification
    # Result: data is put in files in timeseries_periodic_dir, in one file per
    #         date/period
    timeseries_periodic_dir = conf.paths.getpath("timeseries_periodic_dir")
    timeseries_periodic_dir /= f"{imagedata_input_parcel_path.stem}"
    start_date = datetime.fromisoformat(conf.period["start_date"])
    end_date = datetime.fromisoformat(conf.period["end_date"])
    images_to_use = conf.parse_image_config(conf.images["images"])
    parceldata_aggregations_to_use = conf.marker.getlist(
        "parceldata_aggregations_to_use"
    )
    ts.calc_timeseries_data(
        input_parcel_path=imagedata_input_parcel_path,
        roi_bounds=roi_bounds,
        roi_crs=roi_crs,
        start_date=start_date,
        end_date=end_date,
        images_to_use=images_to_use,
        timeseries_periodic_dir=timeseries_periodic_dir,
    )

    # STEP 3: Preprocess all data needed for the classification
    # -------------------------------------------------------------
    # Prepare the basic input file with the classes that will be classified to.
    # Remarks:
    #    - this is typically specific for the input dataset and result wanted!!!
    #    - the result is/should be a file with the following columns
    #           - id (=id_column): unique ID for each parcel
    #           - classname (=class_column): the class that must
    #             be classified to.
    #             Remarks: - if in classes_to_ignore_for_train, class not used for train
    #                      - if in classes_to_ignore, the class will be ignored
    #           - pixcount:
    #             the number of S1/S2 pixels in the parcel.
    #             Is -1 if the parcel doesn't have any S1/S2 data.
    classtype_to_prepare = conf.preprocess["classtype_to_prepare"]
    min_parcels_in_class = conf.preprocess.getint("min_parcels_in_class")
    parcel_path = run_dir / f"{input_parcel_filename.stem}_parcel{data_ext}"
    base_filename = f"{input_parcel_filename.stem}_bufm{buffer:g}_weekly"
    prepare_input.prepare(
        input_parcel_path=input_parcel_nogeo_path,
        input_parcel_filetype=input_parcel_filetype,
        timeseries_periodic_dir=timeseries_periodic_dir,
        base_filename=base_filename,
        data_ext=data_ext,
        classtype_to_prepare=classtype_to_prepare,
        classes_refe_path=None,
        min_parcels_in_class=min_parcels_in_class,
        output_parcel_path=parcel_path,
    )

    # Collect all data needed to do the classification in one input file
    parcel_classification_data_path = (
        run_dir / f"{base_filename}_parcel_classdata{data_ext}"
    )
    ts.collect_and_prepare_timeseries_data(
        input_parcel_path=input_parcel_nogeo_path,
        timeseries_dir=timeseries_periodic_dir,
        output_path=parcel_classification_data_path,
        start_date=start_date,
        end_date=end_date,
        images_to_use=images_to_use,
        parceldata_aggregations_to_use=parceldata_aggregations_to_use,
    )

    # STEP 4: Predict with the configured model
    # ---------------------------------
    cross_pred_models = conf.classifier.getint("cross_pred_models", 1)
    test_size = conf.classifier.getfloat("test_size")

    parcel_predictions_proba_all_path, _, _, _ = classification.classify(
        classifier_type=conf.classifier["classifier_type"],
        parcel_path=parcel_path,
        parcel_classification_data_path=parcel_classification_data_path,
        output_dir=run_dir,
        output_base_filename=base_filename,
        test_size=test_size,
        cross_pred_models=cross_pred_models,
        input_model_to_use_path=input_model_to_use_path,
        force=False,
    )

    # STEP 5: do the default, mandatory postprocessing
    # -------------------------------------------------------------
    top_classes = conf.postprocess.getint("top_classes")
    # Postprocess predictions
    parcel_predictions_all_path = run_dir / f"{base_filename}_predict_all{data_ext}"
    parcel_predictions_all_geopath = (
        run_dir / f"{base_filename}_predict_all{geofile_ext}"
    )
    parcel_predictions_all_output_path = (
        run_dir / f"{base_filename}_predict_all_output{output_ext}"
    )
    class_post.calc_top_classes_and_consolidation(
        input_parcel_path=parcel_path,
        input_parcel_probabilities_path=parcel_predictions_proba_all_path,
        input_parcel_geopath=input_parcel_path,
        output_predictions_path=parcel_predictions_all_path,
        output_predictions_geopath=parcel_predictions_all_geopath,
        top_classes=top_classes,
        output_predictions_output_path=parcel_predictions_all_output_path,
    )

    # STEP 6: do the Delany-specific postprocessing
    # -------------------------------------------------------------
    parcel_predictions_all_path = run_dir / f"{base_filename}_predict_all{data_ext}"
    parcel_predictions_all_geopath = (
        run_dir / f"{base_filename}_predict_all{geofile_ext}"
    )
    parcel_predictions_all_output_path = (
        run_dir / f"{base_filename}_predict_all_output{output_ext}"
    )

    delany_postprocess.run(
        parcel_prediction_path=_find_parcel_prediction_file(model_dir, geofile_ext),
        delany_prediction_path=parcel_predictions_all_geopath,
        simplify_tolerance=conf.calc_delany_parcels_params.getfloat(
            "simplify_tolerance"
        ),
        negative_buffer_distance=conf.calc_delany_parcels_params.getfloat(
            "negative_buffer_distance"
        ),
        minimum_parcel_area=conf.calc_delany_parcels_params.getfloat(
            "minimum_parcel_area"
        ),
        parcel_intersection_ratio=conf.calc_delany_parcels_params.getfloat(
            "parcel_intersection_ratio"
        ),
        nb_parallel=conf.general.getint("nb_parallel"),
        force=False,
    )

    logging.shutdown()
