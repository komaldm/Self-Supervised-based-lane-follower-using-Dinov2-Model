#!/usr/bin/env python3
"""ROS 2 AutoRace confidence-aware lane control, based on ROBOTIS control_lane.py."""
import math
import time

from geometry_msgs.msg import Twist
import rclpy
from rclpy.node import Node
from std_msgs.msg import Bool, Float64, UInt8


class ControlLaneRobust(Node):
    def __init__(self):
        super().__init__('control_lane')
        for name, default in [
            ('image_center_x', 500.0), ('kp', 0.0025), ('kd', 0.007),
            ('max_linear_speed', 0.05), ('max_angular_speed', 2.0),
            ('lane_timeout_sec', 0.35), ('confidence_timeout_sec', 0.35),
            ('min_confidence', 0.35), ('min_moving_speed', 0.012),
            ('speed_error_scale_px', 160.0), ('speed_turn_scale', 1.25),
            ('publish_rate_hz', 20.0), ('require_confidence', True),
        ]:
            self.declare_parameter(name, default)
        val = lambda k: self.get_parameter(k).value
        self.kp, self.kd = float(val('kp')), float(val('kd'))
        self.center_x = float(val('image_center_x'))
        self.max_speed = float(val('max_linear_speed'))
        self.max_angular = float(val('max_angular_speed'))
        self.min_speed = float(val('min_moving_speed'))
        self.error_scale = max(1.0, float(val('speed_error_scale_px')))
        self.turn_scale = max(.1, float(val('speed_turn_scale')))
        self.min_confidence = float(val('min_confidence'))
        self.lane_timeout = float(val('lane_timeout_sec'))
        self.conf_timeout = float(val('confidence_timeout_sec'))
        self.require_confidence = bool(val('require_confidence'))
        self.requested_speed = self.max_speed
        self.center = None
        self.confidence = 0.0
        self.state = 0
        self.last_lane_time = None
        self.last_conf_time = None
        self.last_state_time = None
        self.last_control_time = None
        self.last_error = 0.0
        self.avoid_active = False
        self.avoid_twist = Twist()
        self.sub_lane = self.create_subscription(Float64, '/control/lane', self.on_lane, 1)
        self.sub_max_vel = self.create_subscription(Float64, '/control/max_vel', self.on_max_vel, 1)
        # Needs remapping if detect and control run without the AutoRace routing node.
        self.sub_conf = self.create_subscription(Float64, '/detect/lane_confidence', self.on_conf, 1)
        self.sub_state = self.create_subscription(UInt8, '/detect/lane_state', self.on_state, 1)
        self.sub_avoid_cmd = self.create_subscription(Twist, '/avoid_control', self.on_avoid, 1)
        self.sub_avoid_active = self.create_subscription(Bool, '/avoid_active', self.on_avoid_active, 1)
        self.pub_cmd_vel = self.create_publisher(Twist, '/control/cmd_vel', 1)
        period = 1.0 / max(1.0, float(val('publish_rate_hz')))
        self.timer = self.create_timer(period, self.control_tick)
        self.get_logger().info('Robust lane controller online: stale/lost lane means STOP.')

    def on_lane(self, msg):
        if math.isfinite(msg.data):
            self.center = float(msg.data)
            self.last_lane_time = time.monotonic()

    def on_conf(self, msg):
        self.confidence = float(msg.data) if math.isfinite(msg.data) else 0.0
        self.last_conf_time = time.monotonic()

    def on_state(self, msg):
        self.state = int(msg.data)
        self.last_state_time = time.monotonic()

    def on_max_vel(self, msg):
        if math.isfinite(msg.data):
            self.requested_speed = max(0.0, float(msg.data))

    def on_avoid(self, msg):
        self.avoid_twist = msg

    def on_avoid_active(self, msg):
        self.avoid_active = bool(msg.data)
        if not self.avoid_active:
            self.last_control_time = None
            self.last_error = 0.0

    def control_tick(self):
        if self.avoid_active:
            # Preserve Part I avoidance mode; audit if it is used in Part II.
            self.pub_cmd_vel.publish(self.avoid_twist)
            return
        now = time.monotonic()
        lane_fresh = (self.last_lane_time is not None and
                      now - self.last_lane_time <= self.lane_timeout)
        conf_fresh = (self.last_conf_time is not None and
                      now - self.last_conf_time <= self.conf_timeout)
        state_fresh = (self.last_state_time is not None and
                       now - self.last_state_time <= self.conf_timeout)
        valid = (lane_fresh and self.center is not None and
                 (not self.require_confidence or
                  (conf_fresh and state_fresh and self.state != 0 and
                   self.confidence >= self.min_confidence)))
        if not valid:
            self.last_control_time = None
            self.last_error = 0.0
            self.pub_cmd_vel.publish(Twist())
            return
        error = self.center - self.center_x
        dt = (now - self.last_control_time) if self.last_control_time else None
        # Kd in the Part I code multiplies change-per-frame, not per-second.
        # Keep its tuning scale by referring to nominal 20 Hz frame intervals.
        de = (error - self.last_error) * (0.05 / max(dt, 0.01)) if dt else 0.0
        steering = self.kp * error + self.kd * de
        angular = float(max(-self.max_angular, min(self.max_angular, -steering)))
        self.last_error = error
        self.last_control_time = now
        # Speed depends on lateral error, turn demand and detection quality.
        error_factor = max(.0, 1.0 - min(abs(error) / self.error_scale, 1.0) * .80)
        turn_factor = 1.0 / (1.0 + abs(angular) / self.turn_scale)
        conf_factor = (max(0.0, min(1.0, self.confidence))
                       if self.require_confidence else 1.0)
        limit = min(self.max_speed, self.requested_speed)
        speed = limit * error_factor * turn_factor * conf_factor
        if speed > 0:
            speed = min(limit, max(0.0, speed))
            if speed < self.min_speed:
                speed = 0.0  # no forced minimum when confidence is low
        cmd = Twist()
        cmd.linear.x = speed
        cmd.angular.z = angular if speed > 0 else 0.0
        self.pub_cmd_vel.publish(cmd)

    def shut_down(self):
        self.pub_cmd_vel.publish(Twist())


def main(args=None):
    rclpy.init(args=args)
    node = ControlLaneRobust()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.shut_down()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
