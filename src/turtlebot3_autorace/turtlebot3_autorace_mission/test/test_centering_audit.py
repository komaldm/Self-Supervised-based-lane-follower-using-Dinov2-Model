import pytest

from turtlebot3_autorace_mission.centering_audit import distribution, summarize


def test_missing_data_is_unavailable_not_perfect_tracking():
    result=summarize([],10.)
    assert result['valid_frames']==0
    assert result['near_abs_error_units'] is None
    assert result['measured_odometry_speed_samples'] is None


def test_near_center_and_large_lookahead_error_are_separate_metrics():
    records=[{'topic':'geometry','data':{
        'valid':True,'lookahead_error_units':200.,'source_age_seconds':.3,'state':2,
        'near':{'error_units':0.,'offset_lane_fraction':0.}}}]
    result=summarize(records,1.)
    assert result['lookahead_abs_error_units']['maximum']==200.
    assert result['near_abs_error_units']['maximum']==0.
    assert result['near_abs_visible_lane_fraction']['maximum']==0.


def test_invalid_geometry_is_excluded_and_velocity_is_not_conflated():
    records=[{'topic':'geometry','data':{'valid':False,'near':None}},
        {'topic':'command','data':{'linear':.12}},
        {'topic':'odometry','data':{'linear':.08}}]
    result=summarize(records,1.)
    assert result['geometry_messages']==1 and result['valid_frames']==0
    assert result['commanded_speed_samples']['mean']==.12
    assert result['measured_odometry_speed_samples']['mean']==.08


def test_distribution_rejects_nonfinite_values_and_computes_percentile():
    values=list(range(1,101))+[float('nan'),None]
    result=distribution(values)
    assert result['samples']==100
    assert result['p95']==95
    assert result['mean']==pytest.approx(50.5)
