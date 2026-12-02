#!/usr/bin/env python3
"""Read-only camera-to-lane timing probe; never publishes ROS messages."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import statistics
import time

import rclpy
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CompressedImage, Image
from std_msgs.msg import String


TOPICS = {
    'raw_compressed': '/camera/image_raw/compressed',
    'decoded': '/camera/image',
    'rectified_compressed': '/camera/image_rect/compressed',
    'geometry': '/dinov3/lane_geometry',
}


def distribution(values):
    values = sorted(values)
    if not values:
        return None
    return {'samples': len(values), 'min': values[0], 'mean': statistics.fmean(values),
            'median': statistics.median(values),
            'p95': values[min(len(values)-1, int(.95*len(values)))], 'max': values[-1]}


def summarize(samples):
    result = {'streams': {}, 'matched_stage_callback_ms': {}}
    for name, rows in samples.items():
        if not rows:
            result['streams'][name] = {'received': 0}
            continue
        elapsed = (rows[-1]['arrival_ns']-rows[0]['arrival_ns'])/1e9
        stamps = [row['source_ns'] for row in rows]
        result['streams'][name] = {
            'received': len(rows), 'unique_source_stamps': len(set(stamps)),
            'arrival_hz': (len(rows)-1)/elapsed if elapsed > 0 else None,
            'out_of_order': sum(b < a for a, b in zip(stamps, stamps[1:])),
            'source_stamp_age_ms': distribution([row['age_ms'] for row in rows]),
            'source_stamp_gap_ms': distribution([(b-a)/1e6 for a, b in zip(stamps, stamps[1:]) if b > a]),
            'mean_payload_bytes': statistics.fmean(row.get('bytes', 0) for row in rows),
        }
    for before, after in [('raw_compressed', 'decoded'),
                          ('raw_compressed', 'rectified_compressed'),
                          ('decoded', 'rectified_compressed'),
                          ('rectified_compressed', 'geometry'),
                          ('decoded', 'geometry')]:
        # Match the same source frame. Never subtract unrelated stream means.
        first = {}
        for row in samples[before]:
            first.setdefault(row['source_ns'], row['arrival_ns'])
        differences = [(row['arrival_ns']-first[row['source_ns']])/1e6
                       for row in samples[after] if row['source_ns'] in first]
        result['matched_stage_callback_ms'][before+' -> '+after] = distribution(differences)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seconds', type=float, default=12., help='Measurement seconds per phase')
    parser.add_argument('--output', type=Path, default=Path(__file__).resolve().parents[3]
                        /'log/autorace_tuning/pipeline_stage_latency.json')
    args = parser.parse_args()
    if not 3 <= args.seconds <= 120:
        parser.error('--seconds must be between 3 and 120')
    rclpy.init()
    node = rclpy.create_node('readonly_pipeline_stage_latency')
    capture = False
    samples = {name: [] for name in TOPICS}
    statuses = []
    dimensions = {}

    def image_callback(name, message):
        arrival = time.monotonic_ns()
        now = node.get_clock().now().nanoseconds
        if not capture:
            return
        stamp = message.header.stamp.sec*1_000_000_000+message.header.stamp.nanosec
        if stamp <= 0:
            return
        samples[name].append({'source_ns': stamp, 'arrival_ns': arrival,
                              'age_ms': (now-stamp)/1e6, 'bytes': len(message.data)})
        if isinstance(message, Image):
            dimensions[name] = {'width': message.width, 'height': message.height,
                                'encoding': message.encoding, 'step': message.step}

    def geometry_callback(message):
        arrival = time.monotonic_ns()
        now = node.get_clock().now().nanoseconds
        if not capture:
            return
        data = json.loads(message.data)
        stamp = data.get('source_stamp_ns', 0)
        if stamp > 0:
            samples['geometry'].append({'source_ns': stamp, 'arrival_ns': arrival,
                                        'age_ms': (now-stamp)/1e6,
                                        'valid': data.get('valid'),
                                        'node_source_age_seconds': data.get('source_age_seconds')})

    def status_callback(message):
        if capture:
            statuses.append(json.loads(message.data))

    def spin(seconds):
        deadline = time.monotonic()+seconds
        while time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=.05)

    subscriptions = []
    try:
        spin(2.)
        missing = [TOPICS[k] for k in ('decoded', 'rectified_compressed', 'geometry')
                   if not node.count_publishers(TOPICS[k])]
        if missing:
            raise RuntimeError('Missing live pipeline publishers: '+', '.join(missing))
        for name, kind in [('decoded', Image), ('rectified_compressed', CompressedImage)]:
            subscriptions.append(node.create_subscription(kind, TOPICS[name],
                lambda message, name=name: image_callback(name, message), qos_profile_sensor_data))
        subscriptions.append(node.create_subscription(String, TOPICS['geometry'],
                                                       geometry_callback, qos_profile_sensor_data))
        subscriptions.append(node.create_subscription(String, '/dinov3/status', status_callback, 10))
        report = {
            'checked_at_utc': datetime.now(timezone.utc).isoformat(),
            'measurement_seconds_per_phase': args.seconds,
            'topics': TOPICS, 'image_dimensions': dimensions,
            'clock_offset_applied': False, 'ros_messages_published': 0,
            'cmd_vel_publishers_at_start': node.count_publishers('/cmd_vel'),
            'notes': [
                'All timestamps observed by one PC node. Same-frame stage differences cancel source clock offset.',
                'Callback arrival differences include subscriber delivery and scheduling; they are not internal function timings.',
                'The middle phase adds a remote compressed-image subscriber, which can increase network load.',
                'Source-stamp age is uncorrected and is not calibrated capture-to-steering latency.',
                'No image decoding, parameter changes, launches, controller or motor commands are performed.',
            ], 'phases': {},
        }
        raw_subscription = None
        for phase in ('local_before', 'with_raw_tap', 'local_after'):
            if phase == 'with_raw_tap':
                raw_subscription = node.create_subscription(CompressedImage, TOPICS['raw_compressed'],
                    lambda message: image_callback('raw_compressed', message), qos_profile_sensor_data)
            elif phase == 'local_after' and raw_subscription is not None:
                node.destroy_subscription(raw_subscription)
                raw_subscription = None
            capture = False
            spin(2.)
            samples = {name: [] for name in TOPICS}
            statuses.clear()
            capture = True
            spin(args.seconds)
            capture = False
            entry = summarize(samples)
            if statuses:
                last = statuses[-1]
                entry['dino_latest_status'] = {
                    key: last.get(key) for key in ('errors', 'stale_frames', 'debug_errors',
                    'async_debug_images', 'debug_image_rate_limit', 'mean_decode_seconds',
                    'mean_inference_seconds', 'mean_processing_seconds', 'mean_debug_seconds',
                    'lane_center_available', 'other_lane_publishers')}
                entry['dino_latest_status']['latest'] = last.get('latest')
                entry['dino_latest_status']['runtime'] = last.get('runtime')
            entry['geometry_valid_frames'] = sum(row.get('valid') is True for row in samples['geometry'])
            entry['samples'] = samples
            report['phases'][phase] = entry
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(report, indent=2)+'\n')
            print(json.dumps({'phase': phase, 'streams': entry['streams'],
                              'matched_stage_callback_ms': entry['matched_stage_callback_ms']}), flush=True)
        report['cmd_vel_publishers_at_end'] = node.count_publishers('/cmd_vel')
        args.output.write_text(json.dumps(report, indent=2)+'\n')
        print('Saved: '+str(args.output), flush=True)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
