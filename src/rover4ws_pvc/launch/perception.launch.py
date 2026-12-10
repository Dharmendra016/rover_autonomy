"""Camera + robot model + perception only (no motors): check depth, distances and objects.

    ros2 launch rover4ws_pvc perception.launch.py
    ros2 run rqt_image_view rqt_image_view /perception/annotated
"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import Command, LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    cfg = LaunchConfiguration
    desc = FindPackageShare('rover4ws_description')
    hw = FindPackageShare('rover4ws_hardware')
    robot_description = ParameterValue(Command([
        'xacro ', PathJoinSubstitution([desc, 'urdf', 'pvc_rover.urdf.xacro']), ' use_sim:=false',
        ' cam_z:=', cfg('cam_z'), ' cam_pitch:=', cfg('cam_pitch')]), value_type=str)
    return LaunchDescription([
        DeclareLaunchArgument('source', default_value='rtsp://10.42.0.50:554'),
        DeclareLaunchArgument('cam_z', default_value='0.381'),
        DeclareLaunchArgument('cam_pitch', default_value='0.35'),   # ~20 deg down: floor fit 2026-12-03 (13.2 + 7.0 deg)
        DeclareLaunchArgument('camera_latency', default_value='0.40'),
        DeclareLaunchArgument('detect', default_value='true'),
        Node(package='robot_state_publisher', executable='robot_state_publisher',
             parameters=[{'robot_description': robot_description}]),
        Node(package='rover4ws_hardware', executable='camera_node.py', name='camera', output='screen',
             parameters=[{'source': cfg('source'), 'rtsp_transport': 'udp',
                          'capture_width': 640, 'capture_height': 360, 'width': 640, 'height': 360,
                          'lens_file': PathJoinSubstitution([hw, 'config', 'amb82_lens.yaml']),
                          'latency': ParameterValue(cfg('camera_latency'), value_type=float),
                          'max_age': 0.3, 'rate': 30.0}]),
        Node(package='rover4ws_perception', executable='perception_node.py', name='perception',
             output='screen',
             parameters=[{'detect': ParameterValue(cfg('detect'), value_type=bool),
                          'input_width': 518, 'input_height': 294}]),
    ])
