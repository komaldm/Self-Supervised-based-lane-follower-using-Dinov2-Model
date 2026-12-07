#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Separate AutoRace-based controller consuming stamped DINO lane geometry."""
import json
import math
import signal
import time

import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rcl_interfaces.msg import SetParametersResult
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.signals import SignalHandlerOptions
from std_msgs.msg import Bool, Float64, String

from .adaptive_lane import AdaptiveLane, AdaptiveSettings


class AdaptiveControlNode(Node):
    def __init__(self):
        super().__init__('control_lane_adaptive')
        defaults = {**vars(AdaptiveSettings()), 'dry_run': True,
                    'geometry_topic': '/dinov3/lane_geometry', 'cmd_vel_topic': '/cmd_vel',
                    'preview_topic': '/control/adaptive_preview_cmd_vel',
                    'status_topic': '/control/adaptive_lane_status',
                    'emergency_stop_topic': '/control/adaptive_emergency_stop',
                    'motor_node_name': 'turtlebot3_node', 'startup_wait': .3, 'ownership_wait': .2}
        for key, value in defaults.items():
            self.declare_parameter(key, value)
        self.cfg = {key: self.get_parameter(key).value for key in defaults}
        c = self.cfg
        if self.get_parameter('use_sim_time').value or not isinstance(c['dry_run'], bool):
            raise ValueError('Hardware controller requires wall time and boolean dry_run')
        self.engine = AdaptiveLane(AdaptiveSettings(**{key: c[key] for key in vars(AdaptiveSettings())}))
        if not all(math.isfinite(c[key]) and c[key] >= .2 for key in ('startup_wait', 'ownership_wait')):
            raise ValueError('Discovery/ownership waits must be finite and >= 0.2 seconds')
        names = [self.resolve_topic_name(c[key]) for key in ('cmd_vel_topic', 'preview_topic', 'status_topic')]
        if len(set(names)) != len(names) or '/cmd_vel' in names[1:]:
            raise ValueError('Motor, preview and status topics must be distinct')
        self.motor_topic = names[0]
        self.geometry_topic = self.resolve_topic_name(c['geometry_topic'])
        self.preview = self.create_publisher(Twist, c['preview_topic'], 1)
        self.status_pub = self.create_publisher(String, c['status_topic'], 1)
        self.summary_pub = self.create_publisher(String, '/control/adaptive_lane_summary', 1)
        self.output = None
        self.started = time.monotonic()
        self.claimed = None
        self.ownership_fault = ''
        self.estop = self.avoid_active = False
        self.command = (0., 0.)
        self.detail = {'reason': 'starting'}
        self.last_logged_phase = None
        self.last_hold_reason = ''
        self.last_hold_log = 0.
        self.measured_speed = None
        self.measured_angular = None
        self.odom_received = None
        self.perception = {}
        self.subscriptions_owned = [
            self.create_subscription(String, c['geometry_topic'], self.geometry, qos_profile_sensor_data),
            self.create_subscription(Float64, '/control/max_vel', self.limit, 1),
            self.create_subscription(Bool, '/avoid_active', self.avoid, 1),
            self.create_subscription(Bool, c['emergency_stop_topic'], self.emergency, 1),
            self.create_subscription(String, '/dinov3/status', self.perception_status, 1),
            self.create_subscription(Odometry, '/odom', self.odometry, qos_profile_sensor_data),
        ]
        self.timer = self.create_timer(1/c['control_rate'], self.step)
        self.status_timer = self.create_timer(.2, self.publish_status)
        self.add_on_set_parameters_callback(self.validate_update)
        self.get_logger().info(
            f"Adaptive AutoRace: straight ceiling={c['cruise_speed']:.2f}, turn target={c['turn_speed']:.2f} m/s; "
            + ('PREVIEW ONLY' if c['dry_run'] else 'drive requested; waiting for fresh lane and exclusive motor ownership'))
        self.get_logger().info(f"Effective acceleration={c['acceleration']:.2f} m/s^2; "
                               f"discovery wait={c['startup_wait']:.2f}s, ownership wait={c['ownership_wait']:.2f}s")

    def validate_update(self, parameters):
        changed = any((p.name == 'use_sim_time' and p.value)
                      or (p.name in self.cfg and p.value != self.cfg[p.name]) for p in parameters)
        return SetParametersResult(successful=not changed,
                                   reason='Restart controller to change settings' if changed else '')

    def geometry(self, message):
        try:
            self.engine.update(json.loads(message.data), time.monotonic(), self.get_clock().now().nanoseconds)
        except (ValueError, TypeError, KeyError, OverflowError):
            self.engine.invalidate('malformed geometry')

    def limit(self, message):
        value = float(message.data)
        self.engine.speed_limit = min(value, self.cfg['cruise_speed']) if math.isfinite(value) and value >= 0 else 0.

    def avoid(self, message):
        self.avoid_active = bool(message.data)
        self.engine.invalidate('avoidance active' if self.avoid_active else 'waiting for new lane after avoidance')

    def emergency(self, message):
        self.estop = self.estop or bool(message.data)
        if self.estop:
            self.engine.invalidate('emergency stop latched; restart required')

    def perception_status(self, message):
        try:
            data = json.loads(message.data)
            if isinstance(data, dict):
                self.perception = {key: data.get(key) for key in
                                   ('runtime', 'inference_fps_latest', 'processing_fps_window')}
        except (ValueError, TypeError):
            pass

    def odometry(self, message):
        stamp = message.header.stamp.sec*1_000_000_000+message.header.stamp.nanosec
        age = (self.get_clock().now().nanoseconds-stamp)/1e9
        speed = message.twist.twist.linear.x
        angular = message.twist.twist.angular.z
        if stamp > 0 and -.1 <= age <= .5 and math.isfinite(speed) and math.isfinite(angular):
            self.measured_speed, self.odom_received = speed, time.monotonic()
            self.measured_angular = angular

    @staticmethod
    def twist(linear=0., angular=0.):
        message = Twist()
        message.linear.x, message.angular.z = float(linear), float(angular)
        return message

    def motor_ready(self):
        motors = [item for item in self.get_subscriptions_info_by_topic(self.motor_topic)
                  if item.node_name == self.cfg['motor_node_name']]
        return len(motors) == 1 and motors[0].topic_type == 'geometry_msgs/msg/Twist'

    def step(self):
        now = time.monotonic()
        linear, angular, detail = self.engine.tick(now, self.get_clock().now().nanoseconds)
        reason = ''
        geometry_publishers = self.count_publishers(self.geometry_topic)
        if self.estop:
            reason = 'emergency stop latched; restart required'
        elif self.avoid_active:
            reason = 'avoidance active'
        elif geometry_publishers != 1:
            reason = 'waiting for geometry publisher' if geometry_publishers == 0 else 'multiple geometry publishers'
        elif self.ownership_fault:
            reason = self.ownership_fault
        elif now-self.started < self.cfg['startup_wait']:
            reason = 'discovery wait'
        if not self.cfg['dry_run']:
            others = max(0, self.count_publishers(self.motor_topic)-int(self.output is not None))
            if others:
                if self.output is not None:
                    self.output.publish(self.twist())
                    self.destroy_publisher(self.output)
                    self.output = None
                self.ownership_fault = 'another velocity publisher; restart after stopping other controllers'
                reason = self.ownership_fault
            elif not self.motor_ready():
                reason = 'waiting for one TurtleBot motor subscriber of type Twist'
            elif self.output is None and not reason and linear > 0:
                self.output = self.create_publisher(Twist, self.cfg['cmd_vel_topic'], 1)
                self.claimed = now
            if self.output is not None and now-self.claimed < self.cfg['ownership_wait']:
                reason = 'motor ownership settling'
            if self.output is None:
                reason = reason or detail.get('reason') or 'waiting for a valid nonzero lane command'
        if reason:
            linear = angular = 0.
            self.engine.linear = 0.
            detail = {**detail, 'reason': reason}
        self.command, self.detail = (linear, angular), detail
        self.log_transition(now)
        command = self.twist(linear, angular)
        self.preview.publish(command)
        if self.output is not None:
            self.output.publish(command)

    def log_transition(self, now):
        active = self.command[0] > .001
        phase = 'preview active' if active and self.cfg['dry_run'] else 'drive active' if active else 'holding'
        reason = str(self.detail.get('reason', 'unknown'))
        changed = phase != self.last_logged_phase
        changed_hold = (phase == 'holding' and reason != self.last_hold_reason
                        and now-self.last_hold_log >= .5)
        if changed or changed_hold:
            if phase == 'holding':
                waiting = reason.startswith('waiting') or reason in ('discovery wait', 'motor ownership settling')
                message = ('WAIT: ' if waiting else 'STOP: ')+reason+'; '+json.dumps({key:self.detail.get(key)
                    for key in ('center_error','near_error','source_age','receipt_age','rejected_observation')})
                if waiting:
                    self.get_logger().info(message)
                else:
                    self.get_logger().warning(message)
                self.last_hold_log = now
                self.last_hold_reason = reason
            else:
                self.get_logger().info(f"{phase.upper()}: v={self.command[0]:.3f} m/s, limiter={reason}")
            self.last_logged_phase = phase

    def publish_status(self):
        now = time.monotonic()
        data = {**self.detail, 'dry_run': self.cfg['dry_run'],
                'commanded_speed': self.command[0], 'angular_command': self.command[1],
                'cruise_speed': self.cfg['cruise_speed'], 'turn_speed': self.cfg['turn_speed'],
                'acceleration': self.cfg['acceleration'], 'startup_wait': self.cfg['startup_wait'],
                'ownership_wait': self.cfg['ownership_wait'],
                'dropout_grace': self.cfg['dropout_grace'], 'dropout_speed': self.cfg['dropout_speed'],
                'bridged_dropout_frames': self.engine.bridged_dropout_frames,
                'motor_publisher_active': self.output is not None,
                'dropped_old_frames': self.engine.dropped_old_frames,
                'measured_speed': self.measured_speed if self.odom_received is not None
                and now-self.odom_received <= .5 else None,
                'measured_angular': self.measured_angular if self.odom_received is not None
                and now-self.odom_received <= .5 else None, 'perception': self.perception}
        self.status_pub.publish(String(data=json.dumps(data)))
        def show(value, spec):
            return format(value, spec) if isinstance(value, (int, float)) and math.isfinite(value) else '?'
        summary = (f"v={self.command[0]:.3f} {str(self.detail.get('reason',''))[:22]} "
                   f"e={show(data.get('center_error'),'+.0f')} near={show(data.get('near_error'),'+.0f')} "
                   f"w={self.command[1]:+.2f} wm={show(data.get('measured_angular'),'+.2f')} "
                   f"age={show(data.get('source_age'),'.2f')} dry={int(self.cfg['dry_run'])}")
        self.summary_pub.publish(String(data=summary))

    def shut_down(self):
        if self.output is not None:
            self.output.publish(self.twist())
        self.preview.publish(self.twist())


def main(args=None):
    rclpy.init(args=args, signal_handler_options=SignalHandlerOptions.NO)
    node = None
    def request_stop(signum, frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
    try:
        node = AdaptiveControlNode()
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        if node is not None:
            node.shut_down()
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
