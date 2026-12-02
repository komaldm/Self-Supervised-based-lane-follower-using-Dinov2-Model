"""Single-line tracking uses current evidence with bounded recent width only."""
import numpy as np
import pytest

from dinov2_model.compatibility import native_geometry
from dinov2_model.lane_observation import observe
from dinov2_model.lane_width_memory import LaneWidthMemory

STAMP = 100_000_000_000


def geometry(side='left', only=None, yellow=100, white=620):
    if side == 'right':
        yellow, white = white, yellow
    mask = np.zeros((600, 800), np.uint8)
    for cls, x in ((1, yellow), (2, white)):
        if only is None or only == cls:
            mask[330:, x - 3:x + 4] = cls
    return native_geometry(mask, yellow_side=side)[1]


@pytest.mark.parametrize('side', ['left', 'right'])
@pytest.mark.parametrize('cls', [1, 2])
def test_detected_single_boundary_retains_two_boundary_center_and_state(side, cls):
    memory = LaneWidthMemory(yellow_side=side)
    full = geometry(side)
    memory.apply(full, 800, 600, STAMP, 'camera')
    single = geometry(side, cls)
    corrected = memory.apply(single, 800, 600, STAMP + 100_000_000, 'camera')
    assert abs(single.center - full.center) > 40
    assert corrected.center == pytest.approx(full.center, abs=1e-6)
    assert corrected.state == single.state
    assert corrected.center_points is not single.center_points
    assert corrected.yellow_points == single.yellow_points
    observation = observe(corrected, 800, 600, STAMP + 100_000_000)
    assert observation['near']['lane_width_px'] is None
    assert observation['single_boundary_width']['source'] == 'recent_both_boundaries'


def test_width_memory_fades_without_becoming_an_indefinite_lane_prediction():
    memory = LaneWidthMemory()
    full, single = geometry(), geometry(only=1)
    memory.apply(full, 800, 600, STAMP)
    first = memory.apply(single, 800, 600, STAMP + 500_000_000)
    fading = memory.apply(single, 800, 600, STAMP + 1_500_000_000)
    expired = memory.apply(single, 800, 600, STAMP + 2_100_000_000)
    assert fading.center - single.center == pytest.approx(.5 * (first.center - single.center))
    assert expired is single


@pytest.mark.parametrize('fault', ['stale', 'duplicate', 'camera_change'])
def test_stale_duplicate_or_changed_camera_cannot_reuse_width(fault):
    memory = LaneWidthMemory()
    memory.apply(geometry(), 800, 600, STAMP, 'camera')
    single = geometry(only=1)
    kwargs = {'fresh': fault != 'stale', 'unique': fault != 'duplicate'}
    frame = 'other_camera' if fault == 'camera_change' else 'camera'
    assert memory.apply(single, 800, 600, STAMP + 100_000_000, frame, **kwargs) is single


def test_invalid_current_geometry_is_never_replaced_by_cached_lane():
    memory = LaneWidthMemory()
    memory.apply(geometry(), 800, 600, STAMP)
    invalid = native_geometry(np.zeros((600, 800), np.uint8))[1]
    assert memory.apply(invalid, 800, 600, STAMP + 100_000_000) is invalid
    assert invalid.state == 0 and invalid.center is None


def test_width_correction_is_bounded_and_old_frames_cannot_change_its_age():
    memory = LaneWidthMemory()
    full, single = geometry(yellow=20, white=740), geometry(only=1, yellow=20, white=740)
    memory.apply(full, 800, 600, STAMP)
    corrected = memory.apply(single, 800, 600, STAMP + 100_000_000)
    assert abs(corrected.center - single.center) <= 60. + 1e-9
    assert memory.apply(single, 800, 600, STAMP - 1) is single
    assert memory.stamp == STAMP


def test_width_memory_is_row_dependent_in_perspective_view():
    mask = np.zeros((600, 800), np.uint8)
    for y in range(330, 600):
        half = round(140 + .35 * (y - 330))
        mask[y, 397 - half:404 - half] = 1
        mask[y, 397 + half:404 + half] = 2
    full = native_geometry(mask)[1]
    memory = LaneWidthMemory()
    memory.apply(full, 800, 600, STAMP)
    mask[mask == 2] = 0
    single = native_geometry(mask)[1]
    corrected = memory.apply(single, 800, 600, STAMP + 100_000_000)
    # Use rows well inside the observed width support, where the correction is
    # smaller than the 60-unit bound, so exact current center recovery is possible.
    full_points, corrected_points = dict(full.center_points), dict(corrected.center_points)
    for y in (450, 479, 550):
        assert corrected_points[y] == pytest.approx(full_points[y], abs=1.)
