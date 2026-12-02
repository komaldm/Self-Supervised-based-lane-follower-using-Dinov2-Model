import pytest

from dinov2_model.presentation_metrics import summarize


def row(topic, time, **data):
    return {'topic':topic,'monotonic':time,'data':data}


def test_image_error_units_and_lane_loss_are_reported_separately():
    report = summarize({'samples':[
        row('geometry',1.,valid=True,source_stamp_ns=100,image_width=800,lookahead_error_units=100.),
        row('geometry',2.,valid=False,source_stamp_ns=200,image_width=800,lookahead_error_units=None),
        row('geometry',3.,valid=True,source_stamp_ns=300,image_width=800,lookahead_error_units=-100.),
    ]})
    assert report['center_mae_px'] == 80.
    assert report['center_rmse_px'] == 80.
    assert report['valid_lane_percent'] == pytest.approx(200/3)
    assert report['camera_fps'] is None
    assert report['lap_seconds'] is None


def test_lap_time_requires_explicit_markers_and_metrics_use_that_window():
    report = summarize({'metadata':{'lighting':'dim'},'lap_marks':[
        {'event':'start','monotonic':1.}, {'event':'finish','monotonic':3.}],
        'samples':[row('odometry',0.,linear=1.),row('odometry',1.,linear=.1),
                   row('odometry',3.,linear=.1),row('odometry',4.,linear=1.)]})
    assert report['lap_seconds'] == 2.
    assert report['average_measured_mps'] == .1
    assert report['lighting'] == 'dim'


def test_latency_proxy_is_not_mislabeled_as_command_publication_timing():
    sample = row('status',1.,source_age=.2,receipt_age=.02,commanded_speed=.1)
    old = summarize({'samples':[sample]})
    assert 'proxy' in old['latency_kind']
    assert old['latency_ms_p50'] == 200.
    sample['data']['image_to_command_seconds'] = .25
    new = summarize({'samples':[sample]})
    assert new['latency_kind'] == 'Image to command publication'
    assert new['latency_ms_p50'] == 250.


def test_missing_data_is_not_a_zero_or_a_successful_lap():
    report = summarize({'samples':[]})
    for key in ('camera_fps','lane_fps','center_mae_px','average_measured_mps','latency_ms_p50','lap_seconds'):
        assert report[key] is None
    assert report['completion'] == 'Not labeled'
