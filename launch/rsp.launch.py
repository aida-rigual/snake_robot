# urdf_example/launch/display_rviz.launch.py
import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration, Command, FindExecutable
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

def generate_launch_description():
    pkg = get_package_share_directory('urdf_example')
    xacro_file = os.path.join(pkg, 'description', 'urdf_example.xacro')
    rviz_cfg   = os.path.join(pkg, 'config', 'rviz_config_file.rviz')

    use_rviz = LaunchConfiguration('use_rviz', default='true')
    declare_use_rviz = DeclareLaunchArgument(
        'use_rviz', default_value='true',
        description='Lanzar RViz')

    # Robot State Publisher con xacro
    rsp = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        output='screen',
        parameters=[{
            'robot_description': ParameterValue(
                Command([FindExecutable(name='xacro'), ' ', xacro_file]),
                value_type=str
            ),
            'publish_frequency': 50.0
        }]
    )

    # (Opcional) GUI para mover joints a mano
    jsp_gui = Node(
        package='joint_state_publisher_gui',
        executable='joint_state_publisher_gui',
        output='screen'
    )

    # RViz (puedes poner otro .rviz o abrir vacío)
    rviz = Node(
        package='rviz2',
        executable='rviz2',
        arguments=['-d', rviz_cfg],
        output='screen',
        condition=IfCondition(use_rviz)
    )

    return LaunchDescription([
        declare_use_rviz,
        rsp,
        jsp_gui,
        rviz
    ])
