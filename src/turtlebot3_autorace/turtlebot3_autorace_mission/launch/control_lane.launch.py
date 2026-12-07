#!/usr/bin/env python3
#
# Copyright 2025 ROBOTIS CO., LTD.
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
# Author: Hyungyu Kim

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    defaults = {
        'speed_profile': 'original',
        'cruise_speed': '',
        'straight_error_limit': '100.0',
        'acceleration': '',
        'lane_timeout': '1.0',
        'turn_speed': '0.10',
        'max_angular': '2.0',
        'wheel_separation': '0.160',
        'max_wheel_speed': '0.20',
        'kp': '0.001',
        'kd': '0.0003',
        'derivative_filter': '0.20',
        'max_damping': '0.15',
        'steering_reference_speed': '0.05',
    }
    descriptions = {
        'speed_profile': 'original: baseline; improved: straight boost only; fast: separate turn target and speed-scaled steering',
        'cruise_speed': 'Straight target, m/s; defaults to 0.12 in fast, 0.06 otherwise',
        'straight_error_limit': 'Center error where the speed boost reaches zero; default 100 of 500',
        'acceleration': 'Forward acceleration limit, m/s^2; default 0.12 in fast, 0.03 otherwise; immediate slowdown',
        'lane_timeout': 'Improved/fast stop after this many seconds without a lane message',
        'turn_speed': 'Fast profile turn target at absolute error 200..300, m/s; not a forced minimum',
        'max_angular': 'Fast profile angular command limit, rad/s',
        'wheel_separation': 'Fast profile wheel separation, m; Burger 0.160',
        'max_wheel_speed': 'Fast profile wheel command envelope, m/s; software limit, not track validation',
        'kp': 'Fast steering proportional gain per 0..1000 center unit',
        'kd': 'Fast filtered derivative gain, change per second; 0 disables damping',
        'derivative_filter': 'Fast derivative filter time constant, seconds',
        'max_damping': 'Fast derivative contribution limit before speed scaling, rad/s',
        'steering_reference_speed': 'Fast steering speed reference, m/s; fixed 0.05 avoids error-dependent gain spikes',
    }
    def make_node(context):
        parameters = {}
        for name in defaults:
            text = LaunchConfiguration(name).perform(context)
            if text:
                parameters[name] = text if name == 'speed_profile' else float(text)
        return [Node(
            package='turtlebot3_autorace_mission',
            executable='control_lane',
            name='control_lane',
            output='screen',
            parameters=[parameters],
            remappings=[
                ('/control/lane', '/detect/lane'),
                ('/control/cmd_vel', '/cmd_vel')
            ]
        )]
    return LaunchDescription([
        *[DeclareLaunchArgument(name, default_value=value, description=descriptions[name])
          for name, value in defaults.items()],
        OpaqueFunction(function=make_node),
    ])
