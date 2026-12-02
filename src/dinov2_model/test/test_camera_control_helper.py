"""Real camera controls can be declared dynamically with no current value."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import itertools

import pytest
from rcl_interfaces.msg import IntegerRange, ParameterDescriptor, ParameterType, ParameterValue

SPEC = importlib.util.spec_from_file_location('robot_camera_transport',
    Path(__file__).resolve().parents[1]/'tools/robot_camera_transport.py')
HELPER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(HELPER)


def descriptor():
    return ParameterDescriptor(type=ParameterType.PARAMETER_NOT_SET, dynamic_typing=True,
        description='Integer64 array[2] range {23123}..{760729}',
        integer_range=[IntegerRange(from_value=23123, to_value=760729)])


def test_unset_supported_dynamic_control_uses_camera_defaults():
    assert HELPER.validate_frame_duration(ParameterValue(type=0), descriptor(), [50000, 50000]) is None


def test_explicit_limits_are_preserved_for_the_report():
    value = ParameterValue(type=ParameterType.PARAMETER_INTEGER_ARRAY, integer_array_value=[33333, 33333])
    assert HELPER.validate_frame_duration(value, descriptor(), [50000, 50000]) == [33333, 33333]


@pytest.mark.parametrize('requested', [[10000, 10000], [800000, 800000]])
def test_unsupported_durations_fail_before_any_camera_change(requested):
    with pytest.raises(RuntimeError, match='outside'):
        HELPER.validate_frame_duration(ParameterValue(type=0), descriptor(), requested)


def test_unset_unknown_control_is_not_blindly_accepted():
    with pytest.raises(RuntimeError, match='descriptor'):
        HELPER.validate_frame_duration(ParameterValue(type=0), ParameterDescriptor(dynamic_typing=True), [50000, 50000])


@pytest.mark.parametrize('value', [ParameterValue(type=4, string_value='auto'),
                                  ParameterValue(type=7, integer_array_value=[33333])])
def test_incompatible_values_are_rejected(value):
    with pytest.raises(RuntimeError, match='two-element'):
        HELPER.validate_frame_duration(value, descriptor(), [50000, 50000])


def test_stuck_camera_stop_escalates_only_for_the_verified_pid(monkeypatch):
    record = {'pid': 42, 'args': ['camera_node'], 'start_ticks': '123'}
    state = {'alive': True}
    signals = []
    def send(pid, sig):
        assert pid == 42
        signals.append(sig)
        if sig == HELPER.signal.SIGKILL:
            state['alive'] = False
    ticks = itertools.count()
    monkeypatch.setattr(HELPER, 'process_record', lambda pid: dict(record))
    monkeypatch.setattr(HELPER, 'alive', lambda pid: state['alive'])
    monkeypatch.setattr(HELPER, 'os', SimpleNamespace(kill=send))
    monkeypatch.setattr(HELPER, 'time', SimpleNamespace(monotonic=lambda: next(ticks), sleep=lambda _: None))
    HELPER.stop(record)
    assert signals == [HELPER.signal.SIGINT, HELPER.signal.SIGTERM, HELPER.signal.SIGKILL]


def test_stop_refuses_changed_process_identity_without_sending_signal(monkeypatch):
    record = {'pid': 42, 'args': ['camera_node'], 'start_ticks': '123'}
    monkeypatch.setattr(HELPER, 'process_record', lambda pid: {**record, 'start_ticks': '456'})
    sent = []
    monkeypatch.setattr(HELPER, 'os', SimpleNamespace(kill=lambda *args: sent.append(args)))
    with pytest.raises(RuntimeError, match='identity changed'):
        HELPER.stop(record)
    assert not sent
