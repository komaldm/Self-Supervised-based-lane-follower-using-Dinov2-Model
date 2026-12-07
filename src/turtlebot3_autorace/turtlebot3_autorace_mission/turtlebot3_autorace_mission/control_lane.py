#!/usr/bin/env python3
#
# Copyright 2018 ROBOTIS CO., LTD.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Author: Leon Jung, Gilbert, Ashe Kim, Hyungyu Kim, ChanHyeong Lee

import math
import json
import signal
import time

from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
import rclpy
from rclpy.node import Node
from rclpy.signals import SignalHandlerOptions
from std_msgs.msg import Bool
from std_msgs.msg import Float64
from std_msgs.msg import String

from .lane_speed import FastSpeedSettings, FastSteering, SpeedRecovery, SpeedSettings, original_speed


class ControlLane(Node):

    def __init__(self):
        super().__init__('control_lane')

        # Opt in explicitly; the ordinary launch command keeps original control.
        self.declare_parameter('speed_profile', 'original')
        self.speed_profile = self.get_parameter('speed_profile').value
        fast = self.speed_profile == 'fast'
        for name, default in [
            ('cruise_speed', 0.25 if fast else 0.10), #0.12, 0.06
            ('straight_error_limit', 100.0), ('acceleration', 0.08), #0.03
            ('lane_timeout', 1.0), ('turn_speed', 0.12), #0.10
            ('max_angular', 2.0), ('wheel_separation', 0.160),
            ('max_wheel_speed', 0.30),                          #0.20
            ('kp', 0.001), ('kd', 0.0003), ('derivative_filter', 0.20),
            ('max_damping', 0.15), ('steering_reference_speed', 0.05),
        ]:
            if name == 'acceleration' and fast:
                default = 0.12
            self.declare_parameter(name, default)
        value = lambda name: self.get_parameter(name).value
        if self.speed_profile not in ('original', 'improved', 'fast'):
            raise ValueError('speed_profile must be original, improved or fast')
        common = dict(
            cruise_speed=float(value('cruise_speed')),
            acceleration=float(value('acceleration')),
            lane_timeout=float(value('lane_timeout')),
        )
        if fast:
            settings = FastSpeedSettings(**common, **{name: float(value(name)) for name in (
                'turn_speed', 'max_angular', 'wheel_separation', 'max_wheel_speed',
                'kp', 'kd', 'derivative_filter', 'max_damping', 'steering_reference_speed')})
        else:
            settings = SpeedSettings(**common, straight_error_limit=float(value('straight_error_limit')))
        self.speed_recovery = SpeedRecovery(settings)
        self.steering = FastSteering(settings) if fast else None
        self.last_angular = 0.0
        self.last_command = (0.0, 0.0)
        self.command_limited = False

        self.sub_lane = self.create_subscription(
            Float64,
            '/control/lane',
            self.callback_follow_lane,
            1
        )
        self.sub_max_vel = self.create_subscription(
            Float64,
            '/control/max_vel',
            self.callback_get_max_vel,
            1
        )
        self.sub_avoid_cmd = self.create_subscription(
            Twist,
            '/avoid_control',
            self.callback_avoid_cmd,
            1
        )
        self.sub_avoid_active = self.create_subscription(
            Bool,
            '/avoid_active',
            self.callback_avoid_active,
            1
        )

        self.pub_cmd_vel = self.create_publisher(
            Twist,
            '/control/cmd_vel',
            1
        )

        # PD control related variables
        self.last_error = 0
        self.MAX_VEL = settings.cruise_speed if fast else 0.1

        # Avoidance mode related variables
        self.avoid_active = False
        self.avoid_twist = Twist()
        self.speed_timer = None
        if self.speed_profile != 'original':
            self.speed_timer = self.create_timer(0.05, self.publish_improved)
        if fast:
            self.measured_speed = None
            self.measured_stamp = None
            self.odom_sub = self.create_subscription(Odometry, '/odom', self.receive_odometry, 1)
            self.status_pub = self.create_publisher(String, '/control/lane_status', 1)
            self.status_timer = self.create_timer(0.5, self.publish_speed_status)
            self.get_logger().info(
                f'AutoRace fast profile: straight={settings.cruise_speed:.3f} m/s, '
                f'turn={settings.turn_speed:.3f} m/s; steering scales with speed')
        else:
            self.get_logger().info(
                f'AutoRace speed profile: {self.speed_profile}; steering gains unchanged')

    def callback_get_max_vel(self, max_vel_msg):
        if not math.isfinite(max_vel_msg.data) or max_vel_msg.data < 0:
            self.get_logger().warning('Ignoring invalid /control/max_vel; expected finite nonnegative value')
            return
        self.MAX_VEL = max_vel_msg.data
        if self.speed_profile != 'original':
            # Changing a limit must not refresh the lane watchdog.
            self.speed_recovery.limit(self.MAX_VEL)
            if not self.avoid_active:
                self.publish_improved()

    def callback_follow_lane(self, desired_center):
        """
        Receive lane center data to generate lane following control commands.

        If avoidance mode is enabled, lane following control is ignored.
        """
        if self.avoid_active:
            return

        center = desired_center.data
        if not math.isfinite(center) or not 0 <= center <= 1000:
            if self.speed_profile != 'original':
                self.speed_recovery.reset()
                self.last_angular = 0.0
                if self.steering is not None:
                    self.steering.reset()
            self.last_command = (0.0, 0.0)
            self.pub_cmd_vel.publish(Twist())
            return
        error = center - 500

        Kp = 0.0010   #0.0025
        Kd = 0.000     #0.007

        angular_z = Kp * error + Kd * (error - self.last_error)
        self.last_error = error

        twist = Twist()
        # Linear velocity: adjust speed based on error (maximum 0.05 limit)
        twist.linear.x = original_speed(error, self.MAX_VEL)
        twist.angular.z = -max(angular_z, -2.0) if angular_z < 0 else -min(angular_z, 2.0)
        if self.speed_profile != 'original':
            self.last_angular = twist.angular.z
            now = time.monotonic()
            if self.steering is not None:
                if not self.speed_recovery.fresh(now):
                    self.steering.reset()
                self.last_angular = self.steering.update(error, now)
            self.speed_recovery.lane(center, self.MAX_VEL, now)
            self.publish_improved()
            return
        self.pub_cmd_vel.publish(twist)

    def publish_improved(self):
        if self.avoid_active:
            return
        now = time.monotonic()
        twist = Twist()
        twist.linear.x = self.speed_recovery.tick(now)
        self.command_limited = False
        if self.speed_recovery.fresh(now) and self.MAX_VEL > 0:
            twist.angular.z = self.last_angular
            if self.speed_profile == 'fast':
                requested = twist.linear.x
                twist.linear.x, twist.angular.z = self.speed_recovery.settings.command(
                    twist.linear.x, self.last_angular)
                self.command_limited = twist.linear.x < requested - 1e-9
                # Feed saturation back into the ramp; never accumulate a hidden
                # higher speed that could jump out when steering demand drops.
                self.speed_recovery.linear = twist.linear.x
        self.last_command = (twist.linear.x, twist.angular.z)
        self.pub_cmd_vel.publish(twist)

    def receive_odometry(self, message):
        measured = message.twist.twist.linear.x
        stamp = message.header.stamp.sec * 1_000_000_000 + message.header.stamp.nanosec
        age = (self.get_clock().now().nanoseconds - stamp) / 1e9
        if math.isfinite(measured) and stamp > 0 and -0.1 <= age <= 0.5:
            self.measured_speed = measured
            self.measured_stamp = time.monotonic()
        else:
            self.measured_speed = self.measured_stamp = None

    def publish_speed_status(self):
        now = time.monotonic()
        speed = self.speed_recovery
        reason = ('avoidance' if self.avoid_active else 'stale or missing lane' if not speed.fresh(now)
                  else 'zero speed limit' if self.MAX_VEL <= 0
                  else 'wheel or angular limit' if self.command_limited else '')
        data = {'profile': self.speed_profile, 'cruise_speed': speed.settings.cruise_speed,
                'turn_speed': speed.settings.turn_speed, 'target_speed': speed.target,
                'speed_limit': self.MAX_VEL,
                'commanded_speed': self.last_command[0], 'angular_command': self.last_command[1],
                'command_limit_active': self.command_limited,
                'center_error': speed.error, 'reason': reason,
                'lane_receipt_age': None if speed.last_lane is None else now - speed.last_lane}
        data.update(kp=speed.settings.kp, kd=speed.settings.kd,
                    error_rate=self.steering.error_rate,
                    proportional_term=self.steering.p_term, damping_term=self.steering.d_term,
                    measured_speed=self.measured_speed if self.measured_stamp is not None
                    and now - self.measured_stamp <= 0.5 else None)
        self.status_pub.publish(String(data=json.dumps(data)))

    def callback_avoid_cmd(self, twist_msg):
        self.avoid_twist = twist_msg

        if self.avoid_active:
            self.last_command = (twist_msg.linear.x, twist_msg.angular.z)
            self.pub_cmd_vel.publish(self.avoid_twist)

    def callback_avoid_active(self, bool_msg):
        changed = self.avoid_active != bool_msg.data
        self.avoid_active = bool_msg.data
        if self.speed_profile != 'original' and changed:
            self.speed_recovery.reset()
            self.last_angular = 0.0
            if self.steering is not None:
                self.steering.reset()
        if self.avoid_active:
            self.get_logger().info('Avoidance mode activated.')
        else:
            self.get_logger().info('Avoidance mode deactivated. Returning to lane following.')
            if self.speed_profile != 'original' and changed:
                self.publish_improved()

    def shut_down(self):
        self.get_logger().info('Shutting down. cmd_vel will be 0')
        twist = Twist()
        self.last_command = (0.0, 0.0)
        self.pub_cmd_vel.publish(twist)


def main(args=None):
    # Keep the context usable for the zero command after Ctrl+C.
    rclpy.init(args=args, signal_handler_options=SignalHandlerOptions.NO)

    def request_stop(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
    node = None
    try:
        node = ControlLane()
        # Bound the wait so Python can handle signals even with no lane input.
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.1)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        if node is not None and rclpy.ok():
            for _ in range(5):
                node.shut_down()
                time.sleep(0.05)
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
