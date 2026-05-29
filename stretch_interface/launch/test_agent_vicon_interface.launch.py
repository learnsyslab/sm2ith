from launch import LaunchDescription
from launch_ros.actions import Node

def generate_launch_description():
    ld = LaunchDescription()

    # set up the node
    stretch_node = Node(
        package="stretch_interface",
        executable="agent_vicon_interface_node",
        name='agent_vicon_interface',
        output='screen',
        emulate_tty=True,
        parameters=[],
    )
    # add the node to the launch description
    ld.add_action(stretch_node)
    return ld 