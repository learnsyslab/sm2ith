from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.actions import TimerAction
from launch_ros.actions import Node
import os

from ament_index_python.packages import get_package_share_directory

def generate_launch_description():
    # Path to the vicon_bridge's all_segments.launch.py
    vicon_bridge_launch_path = os.path.join(
        get_package_share_directory('vicon_bridge'),
        'launch',
        'all_segments.launch.py'
    )

    # Path to the RViz config file (update if needed)
    rviz_config_path = os.path.join(
        get_package_share_directory('sm2ith_run'),
        'rviz',
        'viz_setup.rviz'
    )

    return LaunchDescription([
        # Include vicon_bridge's launch file
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(vicon_bridge_launch_path)
        ),

        # Static transform: world → vicon
        Node(
            package='tf2_ros',
            executable='static_transform_publisher',
            name='static_tf_pub',
            arguments=[
                '0.0', '0.0', '0.0',              # translation: x, y, z
                '0.0', '0.0', '0.0', '1.0',       # rotation: qx, qy, qz, qw
                'vicon/stretch_base/stretch_base', 'base_link' # parent, child frames
            ]
        ),

        # Delay RViz by 2 seconds to avoid TF/rqt warnings
        TimerAction(
            period=2.0,
            actions=[
                Node(
                    package='rviz2',
                    executable='rviz2',
                    name='rviz2',
                    arguments=['-d', rviz_config_path],
                    output='screen'
                )
            ]
        )
    ])
