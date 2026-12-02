"""Direction selection must preserve image coordinates and handle partial lanes."""
import numpy as np
import pytest

from dinov2_model.compatibility import compatible_geometry
from dinov2_model.lane_geometry import estimate


def native_scene(yellow=None, white=None):
    prediction = np.zeros((600, 800), np.uint8)
    for x, cls in ((yellow, 1), (white, 2)):
        if x is not None:
            prediction[288:, x - 3:x + 4] = cls
    return prediction


@pytest.mark.parametrize("side,yellow,white", [("left", 200, 600), ("right", 600, 200)])
def test_both_boundaries_keep_center_scale_in_either_direction(side, yellow, white):
    prediction = native_scene(yellow, white)
    original = prediction.copy()
    gated, result = estimate(prediction, yellow_side=side)
    assert result.state == 2
    assert result.center == pytest.approx(500)
    assert result.yellow_reliability > 50 and result.white_reliability > 50
    assert np.array_equal(prediction, original)
    assert np.all(gated[400, yellow-3:yellow+4] == 1)
    assert np.all(gated[400, white-3:white+4] == 2)


@pytest.mark.parametrize("side,yellow,white", [("left", 200, 600), ("right", 600, 200)])
def test_single_boundary_offset_points_into_lane(side, yellow, white):
    sign = 1 if side == "left" else -1
    _, only_yellow = estimate(native_scene(yellow, None), yellow_side=side)
    _, only_white = estimate(native_scene(None, white), yellow_side=side)
    assert only_yellow.state == 1
    assert only_yellow.center == pytest.approx(yellow * 1000 / 800 + sign * 280)
    assert only_white.state == 3
    assert only_white.center == pytest.approx(white * 1000 / 800 - sign * 280)


@pytest.mark.parametrize("side,yellow,white", [("left", 600, 200), ("right", 200, 600)])
def test_order_inconsistent_with_selected_direction_is_rejected(side, yellow, white):
    _, result = estimate(native_scene(yellow, white), yellow_side=side)
    assert result.state == 0 and result.center is None


def test_inverse_direction_is_plumbed_through_crop_restoration():
    grid = np.zeros((18, 40), np.uint8)
    grid[:, 30:32] = 1
    grid[:, 8:10] = 2
    _, inverse = compatible_geometry(grid, (600, 800), .4, yellow_side="right")
    _, normal = compatible_geometry(grid, (600, 800), .4)
    assert inverse.state == 2 and inverse.center == pytest.approx(500, abs=1)
    assert normal.state == 0 and normal.center is None


def test_default_and_explicit_normal_direction_are_identical():
    for prediction in (native_scene(200, 600), native_scene(200),
                       native_scene(None, 600), native_scene()):
        default_mask, default = estimate(prediction)
        explicit_mask, explicit = estimate(prediction, yellow_side="left")
        assert np.array_equal(default_mask, explicit_mask)
        assert default == explicit


@pytest.mark.parametrize("side", ["auto", "inverse", "RIGHT", "", True])
def test_invalid_direction_rejected(side):
    with pytest.raises(ValueError, match="yellow_side"):
        estimate(native_scene(200, 600), yellow_side=side)
    with pytest.raises(ValueError, match="yellow_side"):
        compatible_geometry(np.zeros((18, 40), np.uint8), (600, 800), .4, yellow_side=side)


def test_inverse_single_boundary_does_not_publish_out_of_frame_center():
    _, invalid = estimate(native_scene(50), yellow_side="right")
    assert invalid.state == 0 and invalid.center is None
    _, absent = estimate(native_scene(), yellow_side="right")
    assert absent.state == 0 and absent.center is None
