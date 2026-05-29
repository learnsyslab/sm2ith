#!/usr/bin/env python3
from setuptools import setup, find_packages
from glob import glob

package_name = "stretch_interface"

setup_args = setup(
    name=package_name,
    version="0.0.1",
    maintainer="Francesco D'Orazio",
    maintainer_email="dorazio@diag.uniroma1.it",
    description="The stretch interface package for ROS2",
    license="BSD",
    install_requires=['setuptools'],
    zip_safe=True,
    packages=[package_name],
    package_dir={"": "src"},
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', glob('launch/*.launch.py')),
        ('share/' + package_name + '/config', glob('config/*')),
        ('share/' + package_name + '/rviz', glob('rviz/*')),
    ],
    entry_points={
    'console_scripts': [
        # 'executable_name = some.module:function'
        'stretch_interface_node = stretch_interface.stretch_interface:main',
        'agent_vicon_interface_node = stretch_interface.agent_vicon_interface:main',
        'real_time_topic_plotter = stretch_interface.real_time_topic_plotter:main',
        'cmd_vs_state_plotter_rt = stretch_interface.cmd_vs_state_plotter_rt:main',
        ],
    },
)