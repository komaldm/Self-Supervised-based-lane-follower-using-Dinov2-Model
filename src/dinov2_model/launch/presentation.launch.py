"""Three-panel presentation viewer; no perception or controller is started."""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('input_image_topic', default_value='/camera/image_rect/compressed'),
        DeclareLaunchArgument('frame_rate', default_value='5.0'),
        Node(package='dinov2_model', executable='presentation_node', output='screen',
             parameters=[{'use_sim_time': False,
                          'source_image_topic': LaunchConfiguration('input_image_topic'),
                          'frame_rate': LaunchConfiguration('frame_rate')}]),
    ])
