#!/usr/bin/env python3
"""Read-only latency measurement using local PC topics; no remote image tap."""
import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import statistics
import time

import rclpy
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CompressedImage, Image
from std_msgs.msg import String


def distribution(values):
    values = sorted(x for x in values if isinstance(x, (int, float)) and math.isfinite(x))
    if not values:
        return None
    return {'samples': len(values), 'median': statistics.median(values),
            'p95': values[min(len(values)-1, math.ceil(.95*len(values))-1)],
            'max': values[-1]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seconds', type=float, default=20.)
    parser.add_argument('--input-topic', default='/camera/image_rect/compressed')
    parser.add_argument('--input-transport', choices=['raw', 'compressed'], default='compressed')
    parser.add_argument('--geometry-topic', default='/dinov3/lane_geometry')
    parser.add_argument('--status-topic', default='/dinov3/status')
    parser.add_argument('--camera-only', action='store_true', help='Allow a source-camera check while DINO is stopped')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if not math.isfinite(args.seconds) or not 5 <= args.seconds <= 120:
        parser.error('Use 5–120 seconds')
    rclpy.init()
    node = rclpy.create_node('readonly_live_latency_measurement')
    qos = QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=1,
                     reliability=ReliabilityPolicy.BEST_EFFORT)
    inputs, geometries, statuses, controls = [], [], [], []
    active = False

    def receive_image(message):
        if active:
            inputs.append((message.header.stamp.sec*1_000_000_000+message.header.stamp.nanosec,
                           time.monotonic_ns(), node.get_clock().now().nanoseconds))

    def receive_json(message, rows):
        if not active:
            return
        try:
            value = json.loads(message.data)
            if isinstance(value, dict):
                rows.append((time.monotonic_ns(), node.get_clock().now().nanoseconds, value))
        except (ValueError, TypeError):
            pass

    subscriptions = [
        node.create_subscription(Image if args.input_transport == 'raw' else CompressedImage,
                                 args.input_topic, receive_image, qos),
        node.create_subscription(String, args.geometry_topic, lambda m: receive_json(m, geometries), qos),
        node.create_subscription(String, args.status_topic, lambda m: receive_json(m, statuses), qos),
        node.create_subscription(String, '/control/adaptive_lane_status', lambda m: receive_json(m, controls), qos),
    ]
    def spin(seconds):
        deadline = time.monotonic()+seconds
        while time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=.03)

    try:
        spin(2.)
        active = True
        started = time.monotonic()
        print('Measuring local image and lane timing; no motion commands.', flush=True)
        spin(args.seconds)
        elapsed = time.monotonic()-started
        active = False
        # Match identical source images; no subtraction of unrelated averages.
        first_input = {}
        for stamp, arrived, _ in inputs:
            first_input.setdefault(stamp, arrived)
        matched = [(arrived-first_input[value['source_stamp_ns']])/1e6
                   for arrived, _, value in geometries
                   if value.get('source_stamp_ns') in first_input]
        def telemetry(key):
            return [value['latest'][key]*1000 for _, _, value in statuses
                    if isinstance(value.get('latest'), dict)
                    and isinstance(value['latest'].get(key), (int, float))]
        def hz(stamps):
            return len(set(stamps))/elapsed
        stamps = sorted(set(stamp for stamp, _, _ in inputs if stamp > 0))
        gaps = [b-a for a, b in zip(stamps, stamps[1:]) if b > a]
        report = {
            'created_utc': datetime.now(timezone.utc).isoformat(),
            'seconds': elapsed, 'input_topic': args.input_topic,
            'input_transport': args.input_transport,
            'camera_fps': hz(stamp for stamp, _, _ in inputs),
            'camera_source_stamp_hz_estimate': 1e9/statistics.median(gaps) if gaps else None,
            'geometry_fps': hz(v.get('source_stamp_ns') for _, _, v in geometries),
            'valid_lane_fps': hz(v.get('source_stamp_ns') for _, _, v in geometries if v.get('valid')),
            'input_source_stamp_age_ms': distribution([(now-stamp)/1e6 for stamp, _, now in inputs if stamp > 0]),
            'source_to_lane_age_ms': distribution([(now-v['source_stamp_ns'])/1e6 for _, now, v in geometries
                                                  if v.get('source_stamp_ns', 0) > 0]),
            'same_frame_local_input_to_geometry_ms': distribution(matched),
            'processing_start_source_age_ms': distribution(telemetry('source_age_at_start_ros_clock')),
            'inference_ms': distribution(telemetry('inference_seconds')),
            'decode_ms': distribution(telemetry('decode_seconds')),
            'buffer_wait_ms': distribution(telemetry('buffer_wait_seconds')),
            'image_to_motor_command_ms': distribution([v['image_to_command_seconds']*1000 for _, _, v in controls
                  if v.get('dry_run') is False and isinstance(v.get('image_to_command_seconds'), (int, float))]),
            'status_samples': len(statuses),
            'perception_errors_last': statuses[-1][2].get('errors') if statuses else None,
            'actuator_publishers_at_end': node.count_publishers('/cmd_vel'),
            'probe_motion_commands': 0, 'clock_offset_applied': False,
            'scope': ('Source ages require aligned camera/PC clocks and trustworthy camera timestamps. '
                      'Same-frame local intervals cancel their clock offset. Motor response is excluded. '
                      'No motor-command samples are expected with the driving controller stopped. '
                      'The probe subscribes only to PC-local image topics during normal use.'),
        }
        output = args.output or Path(__file__).resolve().parents[3]/'log/autorace_tuning'/(
            'latency_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'.json')
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2)+'\n')
        print(json.dumps(report, indent=2))
        print('Saved:', output)
        if not inputs or (not geometries and not args.camera_only):
            raise SystemExit('Incomplete measurement: camera input or lane geometry was missing; inspect the saved report.')
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
