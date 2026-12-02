"""Presentation joins exact frames and evaluates only the explicitly marked lap."""
import copy
import json

import cv2
import numpy as np
import pytest

from dinov2_model.presentation_node import FrameJoiner, display_geometry
from dinov2_model.presentation_view import render, presentation_lines
from dinov2_model.presentation_metrics import summarize
from dinov2_model.evaluation_plots import export_evaluation, evaluation_rows


def observation(stamp=10, valid=True):
    return {'source_stamp_ns':stamp, 'valid':valid, 'state':2 if valid else 0,
            'image_width':640, 'image_height':480, 'lookahead_error_units':50. if valid else None,
            'lookahead_row':383, 'reason':'both boundaries' if valid else 'insufficient current boundary evidence',
            'centerline_samples':[{'row':y, 'center_px':352.} for y in (288,312,336,360,383,408,432,450)]}


def test_three_panels_never_join_different_camera_stamps():
    joiner = FrameJoiner(capacity=4)
    for kind in ('camera', 'yellow', 'white'):
        joiner.put(10, kind, kind)
    joiner.put(11, 'geometry', observation(11))
    assert joiner.take() is None
    joiner.put(10, 'geometry', observation(10))
    stamp, frame = joiner.take()
    assert stamp == 10 and frame['geometry']['source_stamp_ns'] == stamp
    joiner.put(10, 'camera', 'old duplicate')
    assert joiner.take() is None
    for stamp in range(12, 100):
        joiner.put(stamp, 'camera', None)
    assert len(joiner.frames) <= 4


def test_display_uses_published_center_and_roi_without_hardware_labels():
    data = observation()
    original = copy.deepcopy(data)
    geometry = display_geometry(data)
    assert geometry.center == 550.
    mask = np.zeros((480,640),np.uint8)
    mask[264:,100:110] = 1
    mask[264:,520:530] = 2
    image = render(np.zeros((480,640,3),np.uint8), mask, geometry, 99., roi_y_start=.55,
                   requested={'image_presentation'}, lane_fps=20.,
                   model_label='DINOv2 [cuda/fp32]')['image_presentation']
    assert image.shape == (514,1920,3)
    # The actual full-width ROI is drawn in segmentation and tracking panels.
    color = np.array([230,70,230])
    assert np.any(np.all(image[34+264,640:1280] == color,axis=1))
    first, second = presentation_lines(geometry,640,model_label='DINOv2 [cuda/fp32]',lane_fps=20.)
    assert 'cuda' not in first.lower() and 'fp32' not in first.lower()
    assert '+32 px' in second and '20.0' in second and 'Cmd: --' in second
    assert data == original
    lost = display_geometry(observation(valid=False))
    assert lost.center is None and not lost.center_points


def row(topic,t,**data):
    return {'topic':topic,'monotonic':t,'data':data}


def test_summary_deduplicates_frames_and_reports_bias_and_real_sample_scope():
    r = {'samples':[row('geometry',1.,**observation(10)),
                    row('geometry',1.1,**observation(10)),
                    row('geometry',2.,**observation(20,False)),
                    row('geometry',3.,**observation(30))]}
    s = summarize(r)
    assert s['center_mae_px'] == 32.
    assert s['center_mae_units'] == 50.
    assert s['valid_lane_percent'] == pytest.approx(200/3)
    assert s['lane_loss_events'] == 1 and s['longest_lane_loss_ms'] == 1000.
    assert s['center_error_samples'] == 2
    assert s['average_measured_mps'] is None and s['moving_seconds'] is None
    assert s['latency_ms_mean'] is None


def test_png_report_and_table_use_lap_only_and_show_missing_ground_truth(tmp_path,monkeypatch):
    import matplotlib
    matplotlib.use('Agg',force=True)
    data = {'metadata':{'lighting':'dim','label':'Test fixture'},
            'lap_marks':[{'event':'start','monotonic':1.},{'event':'finish','monotonic':3.}],
            'samples':[row('geometry',0.,**{**observation(1),'lookahead_error_units':400.}),
                       row('geometry',1.,**observation(2)),row('geometry',3.,**observation(3)),
                       row('odometry',1.,linear=.15),row('odometry',3.,linear=.15)]}
    s = export_evaluation(data,tmp_path)
    assert s['lap_seconds'] == 2. and s['center_max_abs_px'] == 32.
    assert s['average_measured_mps'] == pytest.approx(.15)
    assert s['latency_ms_p50'] is None
    assert any(r[1]=='Physical cross-track error' and r[2]=='Not measured' for r in evaluation_rows(s))
    for name in ['evaluation_table','performance','center_error','linear_velocity','timestamp_age','frame_rates']:
        im = cv2.imread(str(tmp_path/(name+'.png')))
        assert im is not None and min(im.shape[:2]) > 200
    assert json.loads((tmp_path/'summary.json').read_text())['lap_source'] == 'Manual start/finish markers'
