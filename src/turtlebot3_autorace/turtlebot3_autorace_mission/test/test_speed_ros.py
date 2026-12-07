# SPDX-License-Identifier: Apache-2.0
"""Exercise the installed AutoRace node on private topics; no robot commands."""
import json
import os
from pathlib import Path
import signal
import subprocess
import time
import uuid

import pytest

pytestmark = pytest.mark.skipif(os.environ.get('AUTORACE_SPEED_ROS_TESTS') != '1',
                                reason='Opt in on isolated ROS domain 174')
ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize('profile,cruise,turn', [
    pytest.param('original', .05, 0., id='original'),
    pytest.param('improved', .06, 0., id='improved'),
    pytest.param('fast', .12, .10, id='fast'),
    pytest.param('fast', .14, .10, id='fast_higher'),
])
def test_installed_speed_profiles(profile, cruise, turn):
    assert os.environ.get('ROS_DOMAIN_ID') == '174'
    assert os.environ.get('ROS_LOCALHOST_ONLY') == '1'
    import rclpy
    from geometry_msgs.msg import Twist
    from nav_msgs.msg import Odometry
    from rclpy.signals import SignalHandlerOptions
    from std_msgs.msg import Bool, Float64, String

    prefix = '/autorace_speed_test_' + uuid.uuid4().hex
    paths = {name: prefix + '/' + name for name in ['lane', 'limit', 'avoid', 'active', 'cmd', 'status', 'odom']}
    args = ['ros2', 'run', 'turtlebot3_autorace_mission', 'control_lane', '--ros-args',
            '-p', 'speed_profile:=' + profile, '-p', 'lane_timeout:=1.0']
    for source, name in [('/control/lane', 'lane'), ('/control/max_vel', 'limit'),
                         ('/avoid_control', 'avoid'), ('/avoid_active', 'active'),
                         ('/control/cmd_vel', 'cmd'), ('/control/lane_status', 'status'), ('/odom', 'odom')]:
        args += ['-r', source + ':=' + paths[name]]
    if profile == 'fast' and cruise != .12:
        args += ['-p', 'cruise_speed:=' + str(cruise), '-p', 'turn_speed:=' + str(turn)]
    validation = ROOT / 'validation'
    validation.mkdir(exist_ok=True)
    label = 'fast_higher' if profile == 'fast' and cruise > .12 else profile
    log_path = validation / ('ros_speed_' + label + '.log')
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    probe = rclpy.create_node('private_autorace_speed_probe')
    records = []
    statuses = []
    sub = probe.create_subscription(Twist, paths['cmd'],
                                    lambda msg: records.append((time.monotonic(), msg)), 100)
    status_sub = probe.create_subscription(String, paths['status'],
                                           lambda msg: statuses.append(json.loads(msg.data)), 10)
    pubs = {name: probe.create_publisher(kind, paths[name], 10)
            for name, kind in [('lane', Float64), ('limit', Float64),
                               ('active', Bool), ('avoid', Twist), ('odom', Odometry)]}

    def spin(seconds, center=None, active=False, odom_age=0.):
        end = time.monotonic() + seconds
        next_frame = next_mode = next_odom = 0.
        while time.monotonic() < end:
            now = time.monotonic()
            if center is not None and now >= next_frame:
                pubs['lane'].publish(Float64(data=float(center)))
                next_frame = now + .25
            if active is not None and now >= next_mode:
                pubs['active'].publish(Bool(data=active))
                next_mode = now + .1
            if now >= next_odom:
                odom = Odometry()
                stamp = probe.get_clock().now().nanoseconds - int(odom_age * 1e9)
                odom.header.stamp.sec, odom.header.stamp.nanosec = divmod(stamp, 1_000_000_000)
                odom.twist.twist.linear.x = .9 * cruise  # Synthetic; never a physical measurement.
                pubs['odom'].publish(odom)
                next_odom = now + .05
            rclpy.spin_once(probe, timeout_sec=.01)

    def latest():
        assert records, log_path.read_text()
        return records[-1][1]

    report = {'profile': profile, 'domain': 174, 'private_prefix': prefix,
              'cruise_speed': cruise, 'turn_speed': turn,
              'hardware_motion_performed': False, 'samples': {}}
    with log_path.open('w') as log:
        process = subprocess.Popen(args, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            deadline = time.monotonic() + 10
            while probe.count_subscribers(paths['lane']) == 0 and time.monotonic() < deadline:
                assert process.poll() is None, log_path.read_text()
                rclpy.spin_once(probe, timeout_sec=.05)
            assert probe.count_subscribers(paths['lane']) == 1, log_path.read_text()
            spin(2.7, 500)
            assert latest().linear.x == pytest.approx(cruise)
            assert latest().angular.z == 0.
            if profile != 'original':
                # Repeated false avoidance messages must not restart acceleration.
                speeds = [msg.linear.x for _, msg in records]
                assert max(speeds) == pytest.approx(cruise)
                acceleration = .12 if profile == 'fast' else .03
                for (ta, a), (tb, b) in zip(records, records[1:]):
                    assert b.linear.x - a.linear.x <= acceleration * (tb-ta) + .002
            for center in [700, 300, 800, 200, 600, 400]:
                start = time.monotonic()
                spin(.45, center)
                error = center - 500
                expected = min(.1 * max(1 - abs(error)/500, 0)**2.2, .05)
                if profile == 'fast':
                    expected = turn if abs(error) >= 200 else (cruise + turn)/2
                # Centers alternate direction, identifying fresh steering commands.
                turning = [msg for stamp, msg in records if stamp >= start and msg.angular.z * error < 0]
                assert turning
                assert all(msg.linear.x <= expected + 1e-9 for msg in turning)
                if profile == 'fast':
                    assert latest().linear.x == pytest.approx(expected)
                    for msg in turning:
                        assert abs(msg.angular.z) <= (.001*abs(error)+.15) * msg.linear.x/.05 + 1e-9
                        assert abs(msg.angular.z) <= 2.0 + 1e-9
                        assert msg.linear.x + .08 * abs(msg.angular.z) <= .2 + 1e-9
                else:
                    assert latest().angular.z == pytest.approx(-.001*error)
                report['samples'][str(center)] = {'speed': latest().linear.x,
                                                   'angular': latest().angular.z}

            # Avoidance is still forwarded, with no lane timer fighting it.
            pubs['active'].publish(Bool(data=True))
            spin(.2, active=True)
            avoid = Twist()
            avoid.linear.x, avoid.angular.z = .012, -.15
            pubs['avoid'].publish(avoid)
            spin(.2, 500, active=True)
            assert latest().linear.x == .012 and latest().angular.z == -.15
            pubs['active'].publish(Bool(data=False))
            spin(.2)
            if profile != 'original':
                deadline = time.monotonic() + 1.
                while (latest().linear.x != 0. or latest().angular.z != 0.) and time.monotonic() < deadline:
                    assert process.poll() is None, log_path.read_text()
                    spin(.05)
                assert latest().linear.x == latest().angular.z == 0.
            spin(2.3, 500)
            assert latest().linear.x == pytest.approx(cruise)

            if profile != 'original':
                # Silence cannot retain motion indefinitely; both components stop.
                spin(1.3)
                assert latest().linear.x == latest().angular.z == 0.
                start = time.monotonic()
                spin(.4, 500)
                assert 0 < latest().linear.x < (.06 if profile == 'fast' else .02)
                pubs['limit'].publish(Float64(data=0.))
                spin(.15, 600)
                assert latest().linear.x == latest().angular.z == 0.
                pubs['limit'].publish(Float64(data=cruise if profile == 'fast' else .1))
                spin(2.3, 500)
                assert latest().linear.x == pytest.approx(cruise)
                pubs['lane'].publish(Float64(data=float('nan')))
                spin(.15)
                assert latest().linear.x == latest().angular.z == 0.
                report.update(stale_lane_stopped=True, invalid_lane_stopped=True,
                              recovered_with_ramp=True, zero_limit_stopped=True)
            if profile == 'fast':
                assert statuses and statuses[-1]['profile'] == 'fast'
                assert statuses[-1]['cruise_speed'] == cruise
                assert statuses[-1]['turn_speed'] == turn
                assert statuses[-1]['kp'] == .001 and statuses[-1]['kd'] == .0003
                assert statuses[-1]['measured_speed'] == pytest.approx(.9 * cruise)
                spin(.8, 500, odom_age=2.)
                assert statuses[-1]['measured_speed'] is None
                assert latest().linear.x > 0.  # Odometry is optional telemetry, not a motion gate.
                report['stale_odometry_not_presented_as_current'] = True
                report['status_topic_verified'] = True
            report['avoidance_handover_passed'] = True
            os.killpg(process.pid, signal.SIGINT)
            process.wait(timeout=10)
            spin(.3)
            assert latest().linear.x == latest().angular.z == 0.
            assert probe.count_publishers(paths['cmd']) == 0
            assert process.returncode == 0, log_path.read_text()
            report['shutdown_zero_passed'] = True
        finally:
            try:
                if process.poll() is None:
                    os.killpg(process.pid, signal.SIGTERM)
                    try:
                        process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid, signal.SIGKILL)
                        process.wait(timeout=5)
            finally:
                probe.destroy_node()
                rclpy.shutdown()
    (validation / ('ros_speed_' + label + '.json')).write_text(json.dumps(report, indent=2)+'\n')
