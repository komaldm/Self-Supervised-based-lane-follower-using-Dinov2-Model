#!/usr/bin/env python3
"""Run on the robot: inspect, apply or restore a frame-rate-only camera control."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import signal
import statistics
import subprocess
import time

import rclpy
from rcl_interfaces.msg import ParameterType
from rcl_interfaces.srv import DescribeParameters, GetParameters, ListParameters, SetParametersAtomically
from rclpy.parameter import Parameter
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CompressedImage

STATE = Path('/tmp/dinov2_camera_fps_backup.json')
CONFIG = Path('/tmp/dinov2_camera_fps.yaml')


def validate_frame_duration(value, descriptor, requested):
    """An unset dynamic control uses camera defaults, not an invalid array."""
    if descriptor.read_only:
        raise RuntimeError('FrameDurationLimits is read-only; no change made')
    if value.type == ParameterType.PARAMETER_NOT_SET:
        declared_array = descriptor.type == ParameterType.PARAMETER_INTEGER_ARRAY
        dynamic_array = (descriptor.dynamic_typing and descriptor.type == ParameterType.PARAMETER_NOT_SET
                         and 'Integer64 array[2]' in descriptor.description)
        if not (declared_array or dynamic_array):
            raise RuntimeError('Unset FrameDurationLimits has no supported integer-array descriptor')
        original = None
    elif value.type == ParameterType.PARAMETER_INTEGER_ARRAY and len(value.integer_array_value) == 2:
        original = list(value.integer_array_value)
    else:
        raise RuntimeError('FrameDurationLimits is not a two-element integer array')
    for bounds in descriptor.integer_range:
        if any(not bounds.from_value <= item <= bounds.to_value for item in requested):
            raise RuntimeError('Requested frame duration is outside the camera-supported range')
    return original


def jpeg_metadata(data):
    """Read quantization tables and dimensions without decoding the image."""
    data = bytes(data)
    if data[:2] != b'\xff\xd8':
        raise ValueError('Camera is not publishing JPEG')
    pos, tables, size = 2, [], None
    while pos+4 <= len(data):
        if data[pos] != 255:
            break
        while pos < len(data) and data[pos] == 255:
            pos += 1
        if pos >= len(data):
            raise ValueError('Truncated JPEG marker')
        marker = data[pos]
        pos += 1
        if marker in (0xda, 0xd9):
            break
        length = int.from_bytes(data[pos:pos+2], 'big')
        if length < 2 or pos+length > len(data):
            raise ValueError('Invalid JPEG segment')
        segment = data[pos+2:pos+length]
        if marker == 0xdb:
            tables.append(segment)
        if marker in (0xc0, 0xc1, 0xc2):
            if len(segment) < 5:
                raise ValueError('Truncated JPEG dimensions')
            size = [int.from_bytes(segment[3:5], 'big'), int.from_bytes(segment[1:3], 'big')]
        pos += length
    if not tables or size is None:
        raise ValueError('JPEG dimensions or quantization tables missing')
    return {'dimensions': size, 'quantization_sha256': hashlib.sha256(b''.join(tables)).hexdigest(),
            'bytes': len(data)}


def process_record(pid):
    base = Path('/proc')/str(pid)
    return {'pid': pid, 'args': [part.decode() for part in (base/'cmdline').read_bytes().split(b'\0') if part],
            'start_ticks': (base/'stat').read_text().split(') ', 1)[1].split()[19]}


def alive(pid):
    try:
        return (Path('/proc')/str(pid)/'stat').read_text().split(') ', 1)[1].split()[0] != 'Z'
    except FileNotFoundError:
        return False


def stop(record):
    current = process_record(record['pid'])
    if current != {key: record[key] for key in current}:
        raise RuntimeError('Camera process identity changed; refusing to stop it')
    for sig, grace in ((signal.SIGINT, 10), (signal.SIGTERM, 5), (signal.SIGKILL, 3)):
        if not alive(record['pid']):
            return
        if process_record(record['pid']) != current:
            raise RuntimeError('Camera process identity changed during shutdown')
        os.kill(record['pid'], sig)
        deadline = time.monotonic()+grace
        while time.monotonic() < deadline:
            if not alive(record['pid']):
                return
            time.sleep(.1)
    raise RuntimeError('Recorded camera process could not stop; no duplicate started')


def start(args):
    with Path('/tmp/dinov2_camera_fps.log').open('a') as log:
        process = subprocess.Popen(args, stdin=subprocess.DEVNULL, stdout=log,
                                   stderr=subprocess.STDOUT, start_new_session=True)
    return process_record(process.pid)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--apply', action='store_true')
    mode.add_argument('--restore', action='store_true')
    parser.add_argument('--fps', type=int, default=20)
    parser.add_argument('--camera-node', default='/camera')
    args = parser.parse_args()
    if not 15 <= args.fps <= 30:
        parser.error('Use source FPS between 15 and 30')
    rclpy.init()
    node = rclpy.create_node('dinov2_camera_fps_setup')

    def rpc(kind, suffix, request):
        client = node.create_client(kind, args.camera_node.rstrip('/')+'/'+suffix)
        try:
            if not client.wait_for_service(timeout_sec=4):
                raise RuntimeError('Camera parameter service unavailable: '+suffix)
            future = client.call_async(request)
            rclpy.spin_until_future_complete(node, future, timeout_sec=5)
            if not future.done() or future.result() is None:
                raise RuntimeError('Camera parameter request timed out: '+suffix)
            return future.result()
        finally:
            node.destroy_client(client)

    def sample():
        frames = []
        errors = []
        def receive(message):
            try:
                row = jpeg_metadata(message.data)
                row['source_ns'] = message.header.stamp.sec*1_000_000_000+message.header.stamp.nanosec
                row['source_age_ms'] = (node.get_clock().now().nanoseconds-row['source_ns'])/1e6
                row['arrival_ns'] = time.monotonic_ns()
                frames.append(row)
            except ValueError as exc:
                errors.append(str(exc))
        sub = node.create_subscription(CompressedImage, '/camera/image_raw/compressed',
                                       receive, qos_profile_sensor_data)
        try:
            deadline = time.monotonic()+8
            while len(frames) < 16 and time.monotonic() < deadline:
                rclpy.spin_once(node, timeout_sec=.1)
            if not frames:
                raise RuntimeError('No valid source JPEG received: '+str(errors[:1]))
            stamps = sorted(set(row['source_ns'] for row in frames))
            gaps = [b-a for a, b in zip(stamps, stamps[1:]) if b > a]
            return {'frames': len(frames), 'dimensions': frames[-1]['dimensions'],
                    'quantization_sha256': frames[-1]['quantization_sha256'],
                    'mean_bytes': statistics.fmean(row['bytes'] for row in frames),
                    'mean_source_stamp_age_ms_on_robot': statistics.fmean(row['source_age_ms'] for row in frames),
                    'arrival_fps_on_robot': ((len(frames)-1)*1e9/(frames[-1]['arrival_ns']-frames[0]['arrival_ns'])
                                             if len(frames) > 1 else None),
                    'source_stamp_fps': 1e9/statistics.median(gaps) if gaps else None}
        finally:
            node.destroy_subscription(sub)

    try:
        end = time.monotonic()+2
        while time.monotonic() < end:
            rclpy.spin_once(node, timeout_sec=.1)
        if (args.apply or args.restore) and node.count_publishers('/cmd_vel'):
            raise RuntimeError('Stop the driving controller before changing camera transport')
        if args.restore:
            record = json.loads(STATE.read_text())
            if record.get('state') != 'applied':
                raise RuntimeError('No applied camera change recorded')
            stop(record['active_camera'])
            record['active_camera'] = start(record['original_camera']['args'])
            record['state'] = 'restored'
            STATE.write_text(json.dumps(record, indent=2)+'\n')
            time.sleep(2.)
            print(json.dumps({'state': 'restored', 'camera': record['active_camera'], 'source': sample()}, indent=2))
            return
        if STATE.exists() and json.loads(STATE.read_text()).get('state') == 'applied':
            if args.apply:
                raise RuntimeError('An applied change already exists; use --restore before another trial')
            saved = json.loads(STATE.read_text())
            current = process_record(saved['active_camera']['pid'])
            if current != saved['active_camera']:
                raise RuntimeError('Recorded camera identity changed; no change made')
            actual = rpc(GetParameters, 'get_parameters',
                         GetParameters.Request(names=['FrameDurationLimits'])).values[0]
            saved['current_frame_duration_limits'] = list(actual.integer_array_value)
            saved['source_current'] = sample()
            print(json.dumps(saved, indent=2))
            return
        names = list(rpc(ListParameters, 'list_parameters', ListParameters.Request(depth=0)).result.names)
        parameter = 'FrameDurationLimits'
        if parameter not in names:
            raise RuntimeError('This camera does not expose FrameDurationLimits; no change made')
        value = rpc(GetParameters, 'get_parameters', GetParameters.Request(names=[parameter])).values[0]
        descriptor = rpc(DescribeParameters, 'describe_parameters',
                         DescribeParameters.Request(names=[parameter])).descriptors[0]
        duration = round(1_000_000/args.fps)
        requested = [duration, duration]
        original_limits = validate_frame_duration(value, descriptor, requested)
        before = sample()
        CONFIG.write_text('/**:\n  ros__parameters:\n    '+parameter+': '+json.dumps(requested)+'\n')
        cameras = []
        for path in Path('/proc').iterdir():
            if not path.name.isdigit():
                continue
            try:
                record = process_record(int(path.name))
                command = record['args']
                if command and Path(command[0]).name == 'camera_node' and 'camera_ros' in command[0]:
                    cameras.append(record)
            except (OSError, ValueError):
                pass
        if len(cameras) != 1:
            raise RuntimeError('Expected exactly one standalone camera_ros process; found '+str(len(cameras)))
        original = cameras[0]
        command = list(original['args'])
        if '--' in command:
            raise RuntimeError('Unexpected camera argument separator; review original command first')
        if '--ros-args' not in command:
            command.append('--ros-args')
        command += ['--params-file', str(CONFIG)]
        report = {'state': 'prepared', 'node': args.camera_node, 'parameter': parameter,
                  'original_frame_duration_limits': original_limits,
                  'original_frame_duration_mode': 'camera_default' if original_limits is None else 'explicit',
                  'requested_fps': args.fps, 'requested_frame_duration_limits': requested,
                  'source_before': before, 'original_camera': original,
                  'restart_command': shlex.join(command), 'config': str(CONFIG),
                  'application_method': 'dynamic_camera_control',
                  'unchanged': ['camera dimensions', 'JPEG quality', 'calibration', 'model', 'ROI', 'gate', 'controller gains'],
                  'limitation': 'Frame duration can affect automatic exposure and motion blur; this is not driving validation.'}
        if not args.apply:
            print(json.dumps(report, indent=2))
            return
        if before['source_stamp_fps'] is None or before['source_stamp_fps'] <= args.fps+1:
            raise RuntimeError('Source rate is already at or below the proposed cap; no change made')
        STATE.write_text(json.dumps(report, indent=2)+'\n')
        control_request_sent = False
        try:
            control_request_sent = True
            parameter_message = Parameter(parameter, Parameter.Type.INTEGER_ARRAY, requested).to_parameter_msg()
            changed = rpc(SetParametersAtomically, 'set_parameters_atomically',
                          SetParametersAtomically.Request(parameters=[parameter_message]))
            if not changed.result.successful:
                control_request_sent = False
                raise RuntimeError('Camera rejected frame duration: '+changed.result.reason)
            time.sleep(1.)
            after = sample()
            actual = rpc(GetParameters, 'get_parameters', GetParameters.Request(names=[parameter])).values[0]
            if list(actual.integer_array_value) != requested or after['dimensions'] != before['dimensions']:
                raise RuntimeError('Frame-rate-only startup override verification failed')
            if after['quantization_sha256'] != before['quantization_sha256']:
                raise RuntimeError('JPEG quantization changed unexpectedly')
            if after['source_stamp_fps'] is None or abs(after['source_stamp_fps']-args.fps) > args.fps*.2:
                raise RuntimeError('Source timestamps did not confirm the requested frame rate')
            report.update(state='applied', active_camera=original, source_after=after)
        except Exception:
            if control_request_sent:
                stop(original)
                report.update(state='restored_after_failure', active_camera=start(original['args']))
            else:
                report.update(state='rejected_no_change', active_camera=original)
            STATE.write_text(json.dumps(report, indent=2)+'\n')
            raise
        STATE.write_text(json.dumps(report, indent=2)+'\n')
        print(json.dumps(report, indent=2))
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
