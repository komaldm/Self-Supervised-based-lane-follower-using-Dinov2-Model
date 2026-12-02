from types import SimpleNamespace

import pytest

from dinov2_model.lane_observation import observe, sample_row


def curve(center_at_row):
    points = [(y, center_at_row(y)) for y in range(470, 600)]
    return SimpleNamespace(state=2, center=center_at_row(479)*1000/800,
        reference_row=479, reason='both boundaries', center_points=points,
        yellow_points=[(y,x-200) for y,x in points],
        white_points=[(y,x+200) for y,x in points])


def test_bend_can_have_large_lookahead_error_and_centered_near_field():
    geometry = curve(lambda y: 400+160*(563-y)/84)
    result = observe(geometry,800,600,12345,'camera')
    assert result['lookahead_error_units'] == pytest.approx(200.)
    assert result['near']['error_units'] == pytest.approx(0., abs=1e-12)
    assert result['near']['offset_lane_fraction'] == pytest.approx(0., abs=1e-12)
    assert result['source_stamp_ns'] == 12345
    assert result['measurement_space'] == 'uncalibrated_camera_image'


def test_visible_lane_fraction_and_error_sign():
    geometry = curve(lambda y: 440.)
    result = observe(geometry,800,600)
    assert result['near']['error_units'] == 50.
    assert result['near']['offset_lane_fraction'] == .1
    assert result['near']['lane_width_px'] == 400.


def test_no_extrapolation_when_near_rows_are_missing():
    geometry = curve(lambda y: 400.)
    geometry.center_points = [(y,x) for y,x in geometry.center_points if y < 540]
    assert sample_row(geometry,800,600,.94)['center_px'] is None


def test_single_boundary_has_no_measured_lane_width():
    geometry = curve(lambda y: 440.)
    geometry.state = 1
    geometry.white_points = []
    sample = sample_row(geometry,800,600,.94)
    assert sample['error_units'] == 50.
    assert sample['offset_lane_fraction'] is None


@pytest.mark.parametrize('fresh,unique', [(False,True),(True,False)])
def test_stale_or_duplicate_observations_are_not_usable(fresh,unique):
    result = observe(curve(lambda y: 440.),800,600,fresh=fresh,unique=unique)
    assert not result['valid']
    assert result['lookahead_error_units'] is None
    assert result['near']['error_units'] is None
    assert not result['centerline_samples']
