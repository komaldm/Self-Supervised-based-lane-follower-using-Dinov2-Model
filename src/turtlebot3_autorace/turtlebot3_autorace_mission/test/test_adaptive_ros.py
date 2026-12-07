"""Real ROS adaptive control on private topics and an isolated non-robot domain."""
import json
import os
from pathlib import Path
import signal
import subprocess
import time
import uuid

import pytest

pytestmark = pytest.mark.skipif(os.environ.get('ADAPTIVE_ROS_TESTS') != '1',
                                reason='Explicit isolated ROS test opt-in required')


@pytest.mark.parametrize('dry_run', [True, False])
def test_preview_drive_watchdogs_and_exclusive_ownership(dry_run, tmp_path):
    assert os.environ.get('ROS_DOMAIN_ID') == '173'
    import rclpy
    from rclpy.signals import SignalHandlerOptions
    from geometry_msgs.msg import Twist
    from std_msgs.msg import Bool, String
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = rclpy.create_node('turtlebot3_node')  # fake motor endpoint in domain 173
    prefix = '/adaptive_test_'+uuid.uuid4().hex
    geometry = node.create_publisher(String, prefix+'/geometry', 1)
    emergency = node.create_publisher(Bool, prefix+'/emergency', 1)
    commands, previews, statuses = [], [], []
    subscriptions = [node.create_subscription(Twist, prefix+'/motor', commands.append, 10),
                     node.create_subscription(Twist, prefix+'/preview', previews.append, 10),
                     node.create_subscription(String, prefix+'/status',
                                              lambda msg: statuses.append(json.loads(msg.data)), 10)]
    def spin(seconds, publish=True, bend=0., stale=False, error=0., missing=False, state=2):
        end = time.monotonic()+seconds
        next_frame = 0.
        while time.monotonic() < end:
            if publish and time.monotonic() >= next_frame:
                stamp = node.get_clock().now().nanoseconds-(2_000_000_000 if stale else 20_000_000)
                data = {'schema_version': 1, 'measurement_space': 'uncalibrated_camera_image',
                        'source_stamp_ns': stamp, 'valid': True, 'fresh': True,
                        'unique_lane_publisher': True, 'state': state, 'lookahead_error_units': error,
                        'lookahead_row': 480, 'near': {'row': 560, 'error_units': 0.},
                        'far': {'row': 400, 'error_units': bend},
                        'centerline_samples': [{'row': 480, 'error_units': 0.}]}
                if missing:
                    data.update(valid=False, state=0, lookahead_error_units=None,
                                reason='insufficient current boundary evidence')
                geometry.publish(String(data=json.dumps(data)))
                next_frame = time.monotonic()+.08
            rclpy.spin_once(node, timeout_sec=.02)

    args = ['ros2', 'launch', 'turtlebot3_autorace_mission', 'control_lane_adaptive.launch.py',
            'dry_run:='+str(dry_run).lower(), 'geometry_topic:='+prefix+'/geometry',
            'turn_speed:=0.12',
            'startup_wait:=0.30', 'ownership_wait:=0.20',
            'cmd_vel_topic:='+prefix+'/motor', 'preview_topic:='+prefix+'/preview',
            'status_topic:='+prefix+'/status', 'emergency_stop_topic:='+prefix+'/emergency']
    log = tmp_path/'controller.log'
    duplicate = None
    with log.open('w') as output:
        process = subprocess.Popen(args, stdout=output, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            spin(1.3, error=470.)
            assert statuses, log.read_text()
            assert statuses[-1]['commanded_speed'] == 0.
            assert not node.count_publishers(prefix+'/motor')
            assert statuses[-1]['reason'] == 'center error exceeds stop_error'
            assert statuses[-1]['startup_wait'] == .3
            assert statuses[-1]['ownership_wait'] == .2
            spin(3.5)
            assert process.poll() is None, log.read_text()
            assert previews and statuses, log.read_text()
            assert max(m.linear.x for m in previews) > .18
            assert not node.count_publishers('/cmd_vel')
            if dry_run:
                assert not commands and not node.count_publishers(prefix+'/motor')
                assert statuses[-1]['motor_publisher_active'] is False
            else:
                assert commands and commands[-1].linear.x > .18
                assert statuses[-1]['motor_publisher_active'] is True
                # Command-publication timing was added after the restored
                # November 30 adapter. Validate it when that optional API exists.
                if 'image_to_command_seconds' in statuses[-1]:
                    assert 0 < statuses[-1]['image_to_command_seconds'] < .8
                    assert statuses[-1]['command_published_stamp_ns'] > statuses[-1]['source_stamp_ns'] > 0
            if dry_run and 'image_to_command_seconds' in statuses[-1]:
                assert statuses[-1]['image_to_command_seconds'] is None
            first = len(previews)
            spin(.25, state=1, error=70.)
            spin(.25, state=2)
            assert previews[first:] and all(m.linear.x > 0 for m in previews[first:])
            assert statuses[-1]['error_rate'] == 0.
            spin(.06)
            first = len(previews)
            spin(.05, missing=True)
            assert len(previews) > first and all(m.linear.x > 0 for m in previews[first:])
            spin(.6)
            assert statuses[-1]['bridged_dropout_frames'] > 0
            spin(.4, missing=True)
            assert previews[-1].linear.x == 0 and previews[-1].angular.z == 0
            spin(.8)
            assert previews[-1].linear.x > 0
            spin(.5, bend=100.)
            assert previews[-1].linear.x <= .12+1e-8 and previews[-1].angular.z < 0
            spin(.7, stale=True)
            assert previews[-1].linear.x == 0 and previews[-1].angular.z == 0
            spin(.8)
            assert previews[-1].linear.x > 0
            if not dry_run:
                duplicate = node.create_publisher(Twist, prefix+'/motor', 1)
                spin(.5)
                assert previews[-1].linear.x == 0
                assert statuses[-1]['motor_publisher_active'] is False
                assert 'another velocity publisher' in statuses[-1]['reason']
                node.destroy_publisher(duplicate);duplicate = None
                spin(.5)
                assert node.count_publishers(prefix+'/motor') == 0
                assert previews[-1].linear.x == 0
            emergency.publish(Bool(data=True));spin(.3)
            emergency.publish(Bool(data=False));spin(.3)
            assert previews[-1].linear.x == 0
        finally:
            if duplicate is not None:
                node.destroy_publisher(duplicate)
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGINT)
                end = time.monotonic()+8
                while process.poll() is None and time.monotonic() < end:
                    rclpy.spin_once(node, timeout_sec=.02)
                if process.poll() is None:
                    os.killpg(process.pid, signal.SIGTERM)
                    process.wait(timeout=5)
            node.destroy_node()
            rclpy.shutdown()
    assert process.returncode == 0, log.read_text()
