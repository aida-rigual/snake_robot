# launch/rsp_sim.launch.py
import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition, UnlessCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
import xacro


def generate_launch_description():
    
    pkg_name  = 'urdf_example'
    base_path = get_package_share_directory(pkg_name)

    
    xacro_file = os.path.join(base_path, 'description', 'urdf_example.xacro')
    robot_description_raw = xacro.process_file(xacro_file).toxml()

    
    rviz_path = os.path.join(base_path, 'config', 'rviz_config_file.rviz')

    
    play_csv_arg = DeclareLaunchArgument('play_csv', default_value='true')  
    csv_arg      = DeclareLaunchArgument('csv',  default_value=os.path.join(base_path, 'config', 'joint_states.csv'))
    topic_arg    = DeclareLaunchArgument('topic', default_value='/joint_states')
    hz_arg       = DeclareLaunchArgument('hz',   default_value='15.0')
    hold_arg     = DeclareLaunchArgument('hold', default_value='1.2')
    order_arg    = DeclareLaunchArgument('order',default_value='yaw_pitch')   
    only_arg     = DeclareLaunchArgument('only_waypoint', default_value='')   
    repeat_arg   = DeclareLaunchArgument('repeat', default_value='true')      
    rviz_arg     = DeclareLaunchArgument('rviz', default_value='true')        

    node_robot_state_publisher = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        output='screen',
        parameters=[{
            'robot_description': robot_description_raw,
            'use_sim_time': True
        }]
    )

    rviz_node = Node(
        package="rviz2",
        executable="rviz2",
        name="rviz2",
        output="log",
        arguments=["-d", str(rviz_path)],
        condition=IfCondition(LaunchConfiguration('rviz'))
    )

    
    csv_node_repeat = Node(
        package='urdf_example',
        executable='csv_joint_state_publisher',  
        output='screen',
        arguments=[
            '--csv',  LaunchConfiguration('csv'),
            '--topic',LaunchConfiguration('topic'),
            '--hz',   LaunchConfiguration('hz'),
            '--hold', LaunchConfiguration('hold'),
            '--order',LaunchConfiguration('order'),
            '--only_waypoint', LaunchConfiguration('only_waypoint'),
            '--repeat'
        ],
        condition=IfCondition(LaunchConfiguration('play_csv')) & IfCondition(LaunchConfiguration('repeat'))
    )

    csv_node_once = Node(
        package='urdf_example',
        executable='csv_joint_state_publisher',  
        name='csv_angles_once',
        output='screen',
        arguments=[
            '--csv',  LaunchConfiguration('csv'),
            '--topic',LaunchConfiguration('topic'),
            '--hz',   LaunchConfiguration('hz'),
            '--hold', LaunchConfiguration('hold'),
            '--order',LaunchConfiguration('order'),
            '--only_waypoint', LaunchConfiguration('only_waypoint')

        ],
        condition=IfCondition(LaunchConfiguration('play_csv')) & UnlessCondition(LaunchConfiguration('repeat'))
    )

    return LaunchDescription([

        play_csv_arg, csv_arg, topic_arg, hz_arg, hold_arg, order_arg, only_arg, repeat_arg, rviz_arg,
        node_robot_state_publisher,
        rviz_node,
        csv_node_repeat,
        csv_node_once,
    ])
