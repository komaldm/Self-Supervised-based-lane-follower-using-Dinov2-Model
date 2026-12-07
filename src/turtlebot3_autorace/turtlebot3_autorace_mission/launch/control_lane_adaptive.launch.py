# SPDX-License-Identifier: Apache-2.0
"""Separate adaptive AutoRace controller; preview is the default."""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

from turtlebot3_autorace_mission.adaptive_lane import AdaptiveSettings


def generate_launch_description():
    numeric = vars(AdaptiveSettings())
    waits = {'startup_wait': .3, 'ownership_wait': .2}
    text_defaults = {'geometry_topic': '/dinov3/lane_geometry', 'cmd_vel_topic': '/cmd_vel',
                     'preview_topic': '/control/adaptive_preview_cmd_vel',
                     'status_topic': '/control/adaptive_lane_status',
                     'emergency_stop_topic': '/control/adaptive_emergency_stop',
                     'motor_node_name': 'turtlebot3_node'}
    def make_node(context):
        value = lambda name: LaunchConfiguration(name).perform(context)
        dry_run = value('dry_run').lower()
        if dry_run not in ('true', 'false'):
            raise ValueError('dry_run must be true or false')
        parameters = {key: float(value(key)) for key in numeric}
        AdaptiveSettings(**parameters).validate()
        parameters.update({key: float(value(key)) for key in waits})
        parameters.update({key: value(key) for key in text_defaults})
        parameters.update(dry_run=dry_run == 'true', use_sim_time=False)
        return [Node(package='turtlebot3_autorace_mission', executable='control_lane_adaptive',
                     name='control_lane_adaptive', output='screen', parameters=[parameters])]
    return LaunchDescription([
        DeclareLaunchArgument('dry_run', default_value='true',
                              description='true: preview only; false: publish motor commands after readiness checks'),
        *[DeclareLaunchArgument(key, default_value=str(value)) for key, value in numeric.items()],
        *[DeclareLaunchArgument(key, default_value=str(value)) for key, value in waits.items()],
        *[DeclareLaunchArgument(key, default_value=value) for key, value in text_defaults.items()],
        OpaqueFunction(function=make_node),
    ])
