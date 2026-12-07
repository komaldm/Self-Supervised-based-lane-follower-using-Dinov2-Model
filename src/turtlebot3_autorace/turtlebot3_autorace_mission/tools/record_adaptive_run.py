#!/usr/bin/env python3
"""Record full adaptive-control diagnostics; never launches or drives a robot."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import statistics
import time

import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from std_msgs.msg import String


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seconds', type=float, default=60.)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if not 5 <= args.seconds <= 600:
        parser.error('--seconds must be between 5 and 600')
    workspace = Path(__file__).resolve().parents[4]
    output = args.output or workspace/'log/autorace_tuning'/(
        'adaptive_run_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'.json')
    rclpy.init()
    node = rclpy.create_node('readonly_adaptive_run_recorder')
    rows = []
    def callback(name, message):
        if name in ('status', 'geometry'):
            try:
                data = json.loads(message.data)
            except (ValueError, TypeError):
                return
            if not isinstance(data, dict):
                return
        else:
            twist = message if name == 'command' else message.twist.twist
            data = {'linear': twist.linear.x, 'angular': twist.angular.z}
        rows.append({'topic': name, 'monotonic': time.monotonic(), 'data': data})
    subscriptions = [node.create_subscription(kind, topic,
        lambda message, name=name: callback(name, message), 10)
        for name, kind, topic in [('status', String, '/control/adaptive_lane_status'),
            ('geometry', String, '/dinov3/lane_geometry'), ('command', Twist, '/cmd_vel'),
            ('odometry', Odometry, '/odom')]]
    print(f'Recording diagnostics for {args.seconds:g} seconds. This tool sends no motion commands.', flush=True)
    started = time.monotonic()
    try:
        while time.monotonic()-started < args.seconds:
            rclpy.spin_once(node, timeout_sec=.1)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        statuses = [row['data'] for row in rows if row['topic'] == 'status']
        errors = sorted(abs(row['center_error']) for row in statuses
                        if isinstance(row.get('center_error'), (int, float)))
        report = {'created_utc': datetime.now(timezone.utc).isoformat(),
                  'motion_commands_sent_by_recorder': False,
                  'counts': dict(Counter(row['topic'] for row in rows)),
                  'limiting_reasons': dict(Counter(row.get('reason') for row in statuses)),
                  'image_error_units': {'mean_absolute': statistics.fmean(errors),
                                        'max_absolute': max(errors)} if errors else None,
                  'scope': 'Image error is not calibrated physical cross-track error.', 'samples': rows}
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2)+'\n')
        print('Saved: '+str(output), flush=True)
        print(json.dumps({key: value for key, value in report.items() if key != 'samples'}, indent=2))
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
