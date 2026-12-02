"""Clock checks must retain measured uncertainty when reusing authenticated SSH."""
import importlib.util
import io
import json
from pathlib import Path
from types import SimpleNamespace


def test_reused_connection_measures_offset_without_password_prompt(monkeypatch):
    spec = importlib.util.spec_from_file_location('clock_helper',
        Path(__file__).resolve().parents[1]/'tools/check_robot_clock.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    commands = []
    def popen(command, **kwargs):
        commands.append(command)
        return SimpleNamespace(stdin=io.StringIO(), stdout=io.StringIO('\n'.join([
            json.dumps({'host':'test_robot'}), json.dumps({'remote_ns':1_040_000_000}),
            json.dumps({'remote_ns':2_005_000_000})])+'\n'), wait=lambda **kw: 0)
    monkeypatch.setattr(module.subprocess, 'Popen', popen)
    ticks = iter([1_000_000_000,1_100_000_000,2_000_000_000,2_020_000_000])
    monkeypatch.setattr(module.time, 'time_ns', lambda: next(ticks))
    result = module.measure('ubuntu@test_robot', count=2,
                            control_path=Path('/tmp/test-private/control'), batch_mode=True)
    assert 'ControlPath=/tmp/test-private/control' in commands[0]
    assert 'BatchMode=yes' in commands[0]
    assert result['best_sample'] == {
        'robot_minus_pc_ms': -5., 'round_trip_ms': 20., 'uncertainty_ms': 10.}
    assert result['changes_made'] is False
