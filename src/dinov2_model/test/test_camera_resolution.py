"""Preserve camera projection and refuse signaling a reused process ID."""
import importlib.util
import itertools
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

SPEC = importlib.util.spec_from_file_location('robot_camera_resolution',
    Path(__file__).resolve().parents[1] / 'tools/robot_camera_resolution.py')
HELPER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(HELPER)


def calibration():
    return {'image_width': 800, 'image_height': 600, 'camera_name': 'test_800x600',
            'camera_matrix': {'rows': 3, 'cols': 3, 'data': [389., 0., 391., 0., 390., 272., 0., 0., 1.]},
            'projection_matrix': {'rows': 3, 'cols': 4,
                                 'data': [268., 0., 393., -20., 0., 307., 250., 0., 0., 0., 1., 0.]},
            'distortion_coefficients': {'data': [-.25, .04, -.002, -.0007, 0.]},
            'rectification_matrix': {'data': [1., 0., 0., 0., 1., 0., 0., 0., 1.]}}


def test_scaled_calibration_preserves_normalized_projection_and_original():
    original = calibration()
    scaled = HELPER.scaled_calibration(original, 640, 480)
    points = np.array([[0., .2, -.3], [0., -.1, .2], [1., 2., 3.], [1., 1., 1.]])
    old = np.array(original['projection_matrix']['data']).reshape(3, 4) @ points
    new = np.array(scaled['projection_matrix']['data']).reshape(3, 4) @ points
    assert np.allclose(new[:2] / new[2], .8 * old[:2] / old[2])
    assert scaled['distortion_coefficients'] == original['distortion_coefficients']
    assert scaled['rectification_matrix'] == original['rectification_matrix']
    assert scaled['camera_matrix']['data'][8] == 1.
    assert original == calibration()


@pytest.mark.parametrize('size', [(640, 400), (1000, 750)])
def test_cropped_or_larger_calibration_not_silently_scaled(size):
    with pytest.raises(ValueError, match='same aspect ratio'):
        HELPER.scaled_calibration(calibration(), *size)


def test_reused_camera_pid_never_signaled(monkeypatch):
    record = {'pid': 42, 'args': ['camera_node'], 'start_ticks': '123'}
    monkeypatch.setattr(HELPER, 'alive', lambda pid: True)
    monkeypatch.setattr(HELPER, 'identity', lambda pid: {**record, 'start_ticks': '456'})
    signals = []
    monkeypatch.setattr(HELPER, 'os', SimpleNamespace(kill=lambda *args: signals.append(args)))
    with pytest.raises(AssertionError, match='identity changed'):
        HELPER.stop_camera(record)
    assert not signals


def test_stuck_camera_escalates_only_for_the_recorded_process(monkeypatch):
    record = {'pid': 42, 'args': ['camera_node'], 'start_ticks': '123'}
    running = {'value': True}
    signals = []

    def send(pid, sig):
        assert pid == record['pid']
        signals.append(sig)
        if sig == HELPER.signal.SIGKILL:
            running['value'] = False

    ticks = itertools.count()
    monkeypatch.setattr(HELPER, 'identity', lambda pid: dict(record))
    monkeypatch.setattr(HELPER, 'alive', lambda pid: running['value'])
    monkeypatch.setattr(HELPER, 'os', SimpleNamespace(kill=send))
    monkeypatch.setattr(HELPER, 'time', SimpleNamespace(monotonic=lambda: next(ticks), sleep=lambda _: None))
    HELPER.stop_camera(record)
    assert signals == [HELPER.signal.SIGINT, HELPER.signal.SIGTERM, HELPER.signal.SIGKILL]
