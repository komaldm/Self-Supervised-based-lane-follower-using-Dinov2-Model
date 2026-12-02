"""Map DINOv2 crop predictions to the existing AutoRace geometry interface."""
import math
import cv2
import numpy as np

from .lane_geometry import estimate


GEOMETRY_DEFAULTS = {
    "yellow_side": "left",
    "roi_y_start": .55,
    "roi_x_start": 0.,
    "roi_x_end": 1.,
    "minimum_lane_component_size": 0,
    "minimum_reliable_rows": 8,
    "minimum_row_pixels": 3,
    "lookahead_y_fraction": .80,
    "single_boundary_offset": 280.,
    # Reference pixels at 480px image height / 640px image width, respectively.
    "maximum_boundary_gap": 24.,
    "boundary_gap_fit_error": 8.,
}


def validate_geometry(settings):
    if settings["yellow_side"] not in ("left", "right"):
        raise ValueError("yellow_side must be left or right")
    if not 0 <= settings["roi_y_start"] < settings["lookahead_y_fraction"] <= 1:
        raise ValueError("Require 0 <= roi_y_start < lookahead_y_fraction <= 1")
    if not 0 <= settings["roi_x_start"] < settings["roi_x_end"] <= 1:
        raise ValueError("Require 0 <= roi_x_start < roi_x_end <= 1")
    if (settings["minimum_lane_component_size"] < 0
            or settings["minimum_reliable_rows"] < 3
            or settings["minimum_row_pixels"] < 1
            or not 0 < settings["single_boundary_offset"] < 500):
        raise ValueError("Invalid lane geometry thresholds")
    gap = settings.get('maximum_boundary_gap', GEOMETRY_DEFAULTS['maximum_boundary_gap'])
    error = settings.get('boundary_gap_fit_error', GEOMETRY_DEFAULTS['boundary_gap_fit_error'])
    if (not isinstance(gap, (int, float)) or isinstance(gap, bool) or not math.isfinite(gap)
            or not 0 <= gap <= 24 or not isinstance(error, (int, float)) or isinstance(error, bool)
            or not math.isfinite(error) or not 0 < error <= 8):
        raise ValueError('Require maximum_boundary_gap in [0,24] and boundary_gap_fit_error in (0,8]')


def restore_prediction(grid, shape, training_roi_top):
    """Undo only the training crop/resize; do not invent detections above the crop."""
    h, w = shape[:2]
    top = int(training_roi_top * h)
    if not 0 <= top < h or grid.ndim != 2 or not grid.size:
        raise ValueError("Invalid training crop or prediction grid")
    prediction = np.zeros((h, w), np.uint8)
    prediction[top:] = cv2.resize(grid, (w, h - top), interpolation=cv2.INTER_NEAREST)
    return prediction


def compatible_geometry(grid, shape, training_roi_top, **settings):
    return native_geometry(restore_prediction(grid, shape, training_roi_top), **settings)


def native_geometry(prediction, **settings):
    config = {**GEOMETRY_DEFAULTS, **settings}
    validate_geometry(config)
    return estimate(prediction, **config)
