from launch import LaunchDescription
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory
import os


def generate_launch_description():

    pkg_share = get_package_share_directory('python_scripts_pkg')

    rviz_config = os.path.join(
        pkg_share,
        'config',
        'franka_obstacle_teleop.rviz'
    )

    rviz_node = Node(
        package='rviz2',
        executable='rviz2',
        name='rviz2',
        namespace='teleop',
        arguments=['-d', rviz_config],
        output='screen'
    )

    interactive_obstacle_node = Node(
        package='python_scripts_pkg',
        executable='interactive_obstacle',
        name='interactive_obstacle',
        output='screen'
    )

    collision_avoidance_node = Node(
        package='python_scripts_pkg',
        executable='collision_avoidance',
        name='collision_avoidance',
        output='screen'
    )

    return LaunchDescription([
        rviz_node,
        interactive_obstacle_node,
        collision_avoidance_node
    ])