"""The rqt number must match the controller's actual 0..1000 input scale."""
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from dinov2_model.visualization import center_error_annotation, render


@pytest.mark.parametrize('width,center,units,pixels', [
    (800, 625., '+125.0', '+100.0'), (640, 625., '+125.0', '+80.0'),
    (800, 375., '-125.0', '-100.0'), (800, 500., '+0.0', '+0.0'),
])
def test_annotation_matches_autorace_error_and_native_pixels(width, center, units, pixels):
    text, error = center_error_annotation(SimpleNamespace(center=center), width)
    assert f'{units} units ({pixels} px)' in text
    assert error == pytest.approx((center-500) * width/1000)


def test_missing_center_does_not_show_zero_error():
    text, pixels = center_error_annotation(SimpleNamespace(center=None), 800)
    assert 'unavailable' in text
    assert pixels is None


def test_overlay_draws_exact_error_without_changing_masks_or_geometry(monkeypatch):
    geometry = SimpleNamespace(center=625., reference_row=479,
        yellow_points=[], white_points=[], center_points=[],
        yellow_reliability=100, white_reliability=100, state=2, reason='both boundaries')
    rgb = np.zeros((600, 800, 3), np.uint8)
    gated = np.zeros((600, 800), np.uint8)
    texts = []
    original = cv2.putText
    def capture(image, text, *args, **kwargs):
        texts.append(text)
        return original(image, text, *args, **kwargs)
    monkeypatch.setattr(cv2, 'putText', capture)
    images = render(rgb, gated, geometry, 4., roi_y_start=.55)
    assert any('LOOKAHEAD ERROR +125.0 units (+100.0 px)' in text for text in texts)
    assert any('NEAR IMAGE OFFSET: unavailable' in text for text in texts)
    assert images['image_lane_center'] is images['image_overlay']
    assert images['image_lane_center'][400, 400].tolist() == [255, 255, 255]
    assert geometry.center == 625.
    assert not rgb.any() and not gated.any()
    assert not images['yellow_mask'].any() and not images['white_mask'].any()
