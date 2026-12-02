#!/usr/bin/env python3
"""Run on the robot: reversible 640x480/20 Hz camera trial, no motor output."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import statistics
import subprocess
import time

import rclpy
from rcl_interfaces.srv import GetParameters
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, CompressedImage
import yaml

ROOT = Path.home() / 'turtlebot3_ws/dinov2_camera_resolution'
STATE = ROOT / 'state.json'


def scaled_calibration(calibration, width, height):
    """Scale K and P for the same view; retain distortion and rectification."""
    result = json.loads(json.dumps(calibration))
    sx, sy = width / calibration['image_width'], height / calibration['image_height']
    if abs(sx - sy) > 1e-12 or not 0 < sx <= 1:
        raise ValueError('Trial requires a smaller image with the same aspect ratio')
    result.update(image_width=width, image_height=height)
    for key, columns in [('camera_matrix', 3), ('projection_matrix', 4)]:
        values = result[key]['data']
        if len(values) != 3 * columns:
            raise ValueError('Malformed calibration matrix: ' + key)
        result[key]['data'] = [v * (sx if i < columns else sy if i < 2 * columns else 1)
                               for i, v in enumerate(values)]
    result['camera_name'] = calibration['camera_name'].replace('800x600', '640x480')
    return result


def identity(pid):
    p = Path('/proc') / str(pid)
    return {'pid': pid, 'args': [x.decode() for x in (p / 'cmdline').read_bytes().split(b'\0') if x],
            'start_ticks': (p / 'stat').read_text().split(') ', 1)[1].split()[19]}


def alive(pid):
    try:
        return (Path('/proc') / str(pid) / 'stat').read_text().split(') ', 1)[1].split()[0] != 'Z'
    except FileNotFoundError:
        return False


def stop_camera(record):
    if not alive(record['pid']):
        return
    assert identity(record['pid']) == record, 'Camera process identity changed; refusing to signal it'
    # camera_ros 0.7 can leave its request workers blocked during ROS shutdown.
    # Verify the same PID/start time before every escalation; never signal a
    # replacement process or start a second camera while the old one is alive.
    for sig, timeout in [(signal.SIGINT, 8), (signal.SIGTERM, 4), (signal.SIGKILL, 3)]:
        assert identity(record['pid']) == record, 'Camera process identity changed before signaling'
        os.kill(record['pid'], sig)
        end = time.monotonic() + timeout
        while alive(record['pid']) and time.monotonic() < end:
            time.sleep(.1)
        if not alive(record['pid']):
            return
        assert identity(record['pid']) == record, 'Camera process identity changed during shutdown'
    raise RuntimeError('Camera did not exit; no second instance will be started')


def start_camera(args):
    with (ROOT / 'camera.log').open('a') as log:
        p = subprocess.Popen(args, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                             start_new_session=True)
    return identity(p.pid)


def jpeg_properties(data):
    data = bytes(data)
    if data[:2] != b'\xff\xd8':
        raise ValueError('Expected source JPEG')
    pos, tables, size = 2, [], None
    while pos + 4 <= len(data):
        if data[pos] != 255:
            break
        while data[pos] == 255:
            pos += 1
        marker = data[pos]
        pos += 1
        if marker in (0xda, 0xd9):
            break
        length = int.from_bytes(data[pos:pos + 2], 'big')
        segment = data[pos + 2:pos + length]
        if marker == 0xdb:
            tables.append(segment)
        if marker in (0xc0, 0xc1, 0xc2):
            size = [int.from_bytes(segment[3:5], 'big'), int.from_bytes(segment[1:3], 'big')]
        pos += length
    if size is None or not tables:
        raise ValueError('Incomplete JPEG metadata')
    return {'dimensions': size, 'bytes': len(data),
            'quantization_sha256': hashlib.sha256(b''.join(tables)).hexdigest()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--apply', action='store_true')
    mode.add_argument('--restore', action='store_true')
    mode.add_argument('--commit', action='store_true')
    args = parser.parse_args()
    if ROOT.is_symlink():
        raise RuntimeError('Unexpected camera trial directory symlink')
    ROOT.mkdir(parents=True, exist_ok=True)
    rclpy.init()
    node = rclpy.create_node('camera_resolution_trial_no_motion')

    def spin(seconds):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            rclpy.spin_once(node, timeout_sec=.05)

    def guard():
        if node.count_publishers('/cmd_vel'):
            raise RuntimeError('Stop all driving controllers before reconfiguring the camera')

    def parameters(names):
        c = node.create_client(GetParameters, '/camera/get_parameters')
        try:
            if not c.wait_for_service(timeout_sec=4):
                raise RuntimeError('Camera parameter service unavailable')
            f = c.call_async(GetParameters.Request(names=names))
            rclpy.spin_until_future_complete(node, f, timeout_sec=5)
            if not f.done():
                raise RuntimeError('Camera parameter service timed out')
            values = {}
            for name, value in zip(names, f.result().values):
                values[name] = {1: value.bool_value, 2: value.integer_value,
                                4: value.string_value, 7: list(value.integer_array_value)}.get(value.type)
            return values
        finally:
            node.destroy_client(c)

    def sample(width, height):
        images, infos = [], []

        def image(m):
            row = jpeg_properties(m.data)
            if row['dimensions'] == [width, height]:
                row['source_ns'] = m.header.stamp.sec * 10**9 + m.header.stamp.nanosec
                row['age_ms'] = (node.get_clock().now().nanoseconds - row['source_ns']) / 1e6
                images.append(row)

        si = node.create_subscription(CompressedImage, '/camera/image_raw/compressed', image,
                                      qos_profile_sensor_data)
        sc = node.create_subscription(CameraInfo, '/camera/camera_info', lambda m: infos.append(m)
                                      if (m.width, m.height) == (width, height) else None,
                                      qos_profile_sensor_data)
        try:
            end = time.monotonic() + 15
            while time.monotonic() < end and (len(images) < 24 or not infos):
                spin(.1)
            if len(images) < 12 or not infos:
                raise RuntimeError('Expected camera images/calibration not received')
            stamps = sorted(set(r['source_ns'] for r in images))
            gaps = [b - a for a, b in zip(stamps, stamps[1:])]
            info = infos[-1]
            return {'dimensions': [width, height], 'frames': len(images),
                    'source_fps': 1e9 / statistics.median(gaps),
                    'mean_bytes': statistics.mean(r['bytes'] for r in images),
                    'median_robot_image_age_ms': statistics.median(r['age_ms'] for r in images),
                    'quantization_sha256': images[-1]['quantization_sha256'],
                    'camera_info': {'width': info.width, 'height': info.height,
                                    'k': list(info.k), 'p': list(info.p), 'd': list(info.d)}}
        finally:
            node.destroy_subscription(si)
            node.destroy_subscription(sc)

    def save(record):
        STATE.write_text(json.dumps(record, indent=2) + '\n')
        # Keep the existing frame-rate helper's live process identity current.
        fps_path = Path('/tmp/dinov2_camera_fps_backup.json')
        if fps_path.exists():
            fps = json.loads(fps_path.read_text())
            if fps.get('state') == 'applied' and record.get('active_camera'):
                fps['active_camera'] = record['active_camera']
                fps_path.write_text(json.dumps(fps, indent=2) + '\n')

    def restore(record):
        guard()
        stop_camera(record['active_camera'])
        record['active_camera'] = start_camera(record['restore_args'])
        save(record)
        restored = sample(800, 600)
        if abs(restored['source_fps'] - 20) > 1:
            raise RuntimeError('Original resolution restarted but 20 FPS verification failed')
        record.update(state='restored', restored_sample=restored)
        save(record)

    try:
        spin(2)
        guard()
        if args.restore or args.commit:
            record = json.loads(STATE.read_text())
            if record['state'] not in ('prepared', 'trial', 'kept'):
                raise RuntimeError('No active resolution trial recorded')
            if args.restore:
                restore(record)
            else:
                if record['state'] != 'trial':
                    raise RuntimeError('Only a verified running trial can be committed')
                assert identity(record['active_camera']['pid']) == record['active_camera']
                record['state'] = 'kept'
                save(record)
            print(json.dumps(record, indent=2))
            return
        if STATE.exists() and json.loads(STATE.read_text()).get('state') in ('trial', 'kept'):
            raise RuntimeError('Resolution trial already active; restore before another apply')
        cameras = []
        for path in Path('/proc').iterdir():
            if path.name.isdigit():
                try:
                    r = identity(int(path.name))
                    if r['args'] and Path(r['args'][0]).name == 'camera_node':
                        cameras.append(r)
                except (OSError, ValueError):
                    pass
        if len(cameras) != 1:
            raise RuntimeError('Expected exactly one camera process')
        original = cameras[0]
        original_parameters = parameters(['FrameDurationLimits', 'format', 'jpeg_quality', 'ScalerCrop'])
        if original_parameters['FrameDurationLimits'] != [50000, 50000]:
            raise RuntimeError('Expected the verified 20 FPS baseline')
        before = sample(800, 600)
        matches = []
        for path in (Path.home() / '.ros/camera_info').glob('*.yaml'):
            data = yaml.safe_load(path.read_text())
            if (data.get('image_width') == 800 and data.get('image_height') == 600
                    and data.get('camera_matrix', {}).get('data') == before['camera_info']['k']):
                matches.append((path, data))
        if len(matches) != 1:
            raise RuntimeError('Could not uniquely match the current calibration file')
        source, calibration = matches[0]
        (ROOT / 'original_camera_info.yaml').write_text(source.read_text())
        small = scaled_calibration(calibration, 640, 480)
        # camera_ros includes the explicit raw stream in this OV5647 camera's
        # calibration name. Match it without changing any calibration values.
        small['camera_name'] += '_1296x972_SGBRG10_CSI2P'
        calibration_path = ROOT / 'camera_info_640.yaml'
        calibration_path.write_text(yaml.safe_dump(small, sort_keys=False))
        config = {'format': original_parameters['format'], 'width': 640, 'height': 480,
                  'sensor_mode': '1296:972', 'FrameDurationLimits': [50000, 50000],
                  'jpeg_quality': original_parameters['jpeg_quality'],
                  'camera_info_url': calibration_path.as_uri()}
        config_path = ROOT / 'camera_640.yaml'
        config_path.write_text(yaml.safe_dump({'/**': {'ros__parameters': config}}, sort_keys=False))
        base = list(original['args'])
        if '--ros-args' not in base:
            base.append('--ros-args')
        restore_args = base + ['-p', 'FrameDurationLimits:=[50000,50000]']
        trial_args = base + ['--params-file', str(config_path)]
        record = {'state': 'prepared', 'original_camera': original, 'original_parameters': original_parameters,
                  'original_calibration': str(source), 'before': before, 'restore_args': restore_args,
                  'trial_args': trial_args, 'config': str(config_path), 'active_camera': original,
                  'motion_commands_sent': 0}
        save(record)
        guard()
        stop_camera(original)
        record['active_camera'] = start_camera(trial_args)
        save(record)
        try:
            after = sample(640, 480)
            if abs(after['source_fps'] - 20) > 1:
                raise RuntimeError('Trial is not running at 20 FPS')
            if after['quantization_sha256'] != before['quantization_sha256']:
                raise RuntimeError('JPEG quantization changed unexpectedly')
            if after['camera_info']['k'] != small['camera_matrix']['data']:
                raise RuntimeError('Scaled camera calibration was not loaded')
            record.update(state='trial', after=after)
            save(record)
        except Exception:
            restore(record)
            raise
        print(json.dumps(record, indent=2))
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
