"""
RGB-only stack on the REAL rover (no Gazebo, real clock).

  ros2 launch rover4ws_rgb_navigation rgb_real.launch.py video_device:=/dev/video0

Started here:
  robot_state_publisher (URDF -> static TF: camera, IMU, wheels)
  v4l2_camera            USB camera -> /camera/image_raw, /camera/camera_info   (camera:=none to use your own driver)
  four_ws_kinematics     /cmd_vel -> /steering_controller/commands, /wheel_controller/commands
  wheel_odometry + EKF   -> odom -> base_footprint
  rgb_perception         SegFormer + YOLO + corridor + optical-flow odometry
  local_map_node, Nav2 (Smac Hybrid-A* + MPPI), collision_monitor, safety_gate, goal_manager

NOT included - must come from your hardware (see docs/10 and docs/12):
  * IMU driver publishing   /imu/data            (sensor_msgs/Imu, frame imu_link)
  * motor/steering bridge   subscribing /steering_controller/commands + /wheel_controller/commands
                            (Float64MultiArray, order FL FR RL RR: rad, rad/s) and publishing
                            /joint_states (fl/fr/rl/rr _steer_joint positions, _wheel_joint velocities)
  * a HARDWARE e-stop that cuts motor power
"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, LogInfo, TimerAction
from launch.conditions import IfCondition
from launch.substitutions import Command, LaunchConfiguration, PathJoinSubstitution, PythonExpression
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare
from nav2_common.launch import RewrittenYaml


def real_time(path):
    """The shared YAML files are written for simulation (use_sim_time: true) - rewrite to false."""
    return RewrittenYaml(source_file=path, param_rewrites={'use_sim_time': 'False'},
                         convert_types=True)


def generate_launch_description():
    cfg = LaunchConfiguration
    rgb = FindPackageShare('rover4ws_rgb_navigation')
    loc = FindPackageShare('rover4ws_localization')
    desc = FindPackageShare('rover4ws_description')
    nav_params = real_time(PathJoinSubstitution([rgb, 'config', 'rgb_mppi_nav2.yaml']))
    ekf_params = real_time(PathJoinSubstitution([loc, 'config', 'ekf_vo.yaml']))
    rt = {'use_sim_time': False}
    to_nav = [('cmd_vel', 'cmd_vel_nav')]
    robot_description = ParameterValue(
        Command(['xacro ', PathJoinSubstitution([desc, 'urdf', 'rover4ws.urdf.xacro'])]), value_type=str)

    nav_nodes = ['controller_server', 'planner_server', 'behavior_server', 'bt_navigator',
                 'collision_monitor']
    navigation = [
        Node(package='rover4ws_rgb_navigation', executable='local_map_node.py', output='screen',
             parameters=[rt]),
        Node(package='nav2_controller', executable='controller_server', output='screen',
             parameters=[nav_params], remappings=to_nav),
        Node(package='nav2_planner', executable='planner_server', name='planner_server',
             output='screen', parameters=[nav_params]),
        Node(package='nav2_behaviors', executable='behavior_server', name='behavior_server',
             output='screen', parameters=[nav_params], remappings=to_nav),
        Node(package='nav2_bt_navigator', executable='bt_navigator', name='bt_navigator',
             output='screen', parameters=[nav_params, {
                 'default_nav_to_pose_bt_xml': PathJoinSubstitution([rgb, 'behavior_trees', 'navigate_4ws.xml']),
                 'default_nav_through_poses_bt_xml': PathJoinSubstitution(
                     [rgb, 'behavior_trees', 'navigate_through_poses_4ws.xml'])}]),
        Node(package='nav2_collision_monitor', executable='collision_monitor',
             name='collision_monitor', output='screen', parameters=[nav_params]),
        Node(package='nav2_lifecycle_manager', executable='lifecycle_manager',
             name='lifecycle_manager_rgb', output='screen',
             parameters=[{'use_sim_time': False, 'autostart': True, 'node_names': nav_nodes}]),
        Node(package='rover4ws_navigation', executable='safety_gate.py', output='screen',
             parameters=[{'use_sim_time': False, 'perception_topic': '/rgb/obstacles'}]),
        Node(package='rover4ws_rgb_navigation', executable='goal_manager.py', output='screen',
             parameters=[rt]),
    ]

    return LaunchDescription([
        DeclareLaunchArgument('camera', default_value='v4l2',
                              description="'v4l2' = start v4l2_camera, 'none' = your own camera driver"),
        DeclareLaunchArgument('video_device', default_value='/dev/video0'),
        DeclareLaunchArgument(
            'seg_model', default_value='nvidia/segformer-b2-finetuned-ade-512-512',
            description='Orin Nano: B2 ~5.6 frames/s (more accurate), '
                        'nvidia/segformer-b0-finetuned-ade-512-512 ~8 frames/s'),
        DeclareLaunchArgument('camera_info_url', default_value='',
                              description='file:///path/to/calibration.yaml from camera_calibration'),
        LogInfo(msg='rgb_real: needs /imu/data (IMU driver) and a motor/steering bridge that publishes '
                    '/joint_states - see the header of rgb_real.launch.py'),

        Node(package='robot_state_publisher', executable='robot_state_publisher',
             parameters=[{'robot_description': robot_description, 'use_sim_time': False}]),
        Node(package='v4l2_camera', executable='v4l2_camera_node', name='camera', output='screen',
             condition=IfCondition(PythonExpression(["'", cfg('camera'), "' == 'v4l2'"])),
             parameters=[{'video_device': cfg('video_device'), 'image_size': [640, 480],
                          'pixel_format': 'YUYV', 'output_encoding': 'rgb8',
                          'camera_frame_id': 'camera_optical_frame',
                          'camera_info_url': cfg('camera_info_url')}],
             remappings=[('image_raw', '/camera/image_raw'), ('camera_info', '/camera/camera_info')]),
        Node(package='rover4ws_gazebo', executable='four_ws_kinematics.py', output='screen',
             parameters=[rt]),
        Node(package='rover4ws_localization', executable='wheel_odometry.py', parameters=[rt]),
        Node(package='robot_localization', executable='ekf_node', name='ekf_filter_node',
             parameters=[ekf_params]),
        Node(package='rover4ws_rgb_perception', executable='rgb_perception_node.py', output='screen',
             parameters=[rt, {'seg_model': cfg('seg_model')}]),
        TimerAction(period=8.0, actions=navigation),
    ])
