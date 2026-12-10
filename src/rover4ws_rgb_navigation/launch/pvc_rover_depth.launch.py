"""Real PVC rover stack using Depth Anything V2 metricized by the camera ground plane.

Motor link defaults to ``none`` so this launch is a dry run until explicitly set to
``link:=wifi``. It expects a calibrated/fixed camera pose and a low-latency camera stream.
"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, TimerAction
from launch.conditions import IfCondition
from launch.substitutions import Command, LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare
from nav2_common.launch import RewrittenYaml


def generate_launch_description():
    cfg = LaunchConfiguration
    nav_pkg = FindPackageShare('rover4ws_rgb_navigation')
    desc_pkg = FindPackageShare('rover4ws_description')
    perception_pkg = FindPackageShare('rover4ws_perception')
    sim_time = False

    def params(pkg, name):
        return RewrittenYaml(
            source_file=PathJoinSubstitution([FindPackageShare(pkg), 'config', name]),
            param_rewrites={'use_sim_time': 'false'}, convert_types=True)

    nav_params = params('rover4ws_rgb_navigation', 'depth_skid_nav2.yaml')
    ekf_params = params('rover4ws_localization', 'ekf_skid.yaml')
    robot_description = ParameterValue(Command([
        'xacro ', PathJoinSubstitution([desc_pkg, 'urdf', 'pvc_rover.urdf.xacro']),
        ' use_sim:=false']), value_type=str)
    to_nav = [('cmd_vel', 'cmd_vel_nav')]
    nav_nodes = ['controller_server', 'planner_server', 'behavior_server',
                 'bt_navigator', 'collision_monitor']

    navigation = [
        Node(package='nav2_controller', executable='controller_server', output='screen',
             parameters=[nav_params], remappings=to_nav),
        Node(package='nav2_planner', executable='planner_server', name='planner_server',
             output='screen', parameters=[nav_params]),
        Node(package='nav2_behaviors', executable='behavior_server', name='behavior_server',
             output='screen', parameters=[nav_params], remappings=to_nav),
        Node(package='nav2_bt_navigator', executable='bt_navigator', name='bt_navigator',
             output='screen', parameters=[nav_params, {
                 'default_nav_to_pose_bt_xml': PathJoinSubstitution(
                     [nav_pkg, 'behavior_trees', 'navigate_4ws.xml']),
                 'default_nav_through_poses_bt_xml': PathJoinSubstitution(
                     [nav_pkg, 'behavior_trees', 'navigate_through_poses_4ws.xml'])}]),
        Node(package='nav2_collision_monitor', executable='collision_monitor',
             name='collision_monitor', output='screen', parameters=[nav_params]),
    ]

    return LaunchDescription([
        DeclareLaunchArgument('link', default_value='none',
                              description='none = dry run; set wifi only when ready to connect motors'),
        DeclareLaunchArgument('source', default_value='rtsp://10.42.0.50:554',
                              description='camera: usb | /dev/videoN | rtsp://...'),
        DeclareLaunchArgument('calibration_file', default_value=''),
        DeclareLaunchArgument('rotate', default_value='none'),
        DeclareLaunchArgument('rtsp_transport', default_value='udp'),
        DeclareLaunchArgument('width', default_value='640'),
        DeclareLaunchArgument('height', default_value='360'),
        DeclareLaunchArgument('hfov', default_value='1.22'),
        DeclareLaunchArgument('model_name', default_value='depth-anything/Depth-Anything-V2-Small-hf'),
        DeclareLaunchArgument('model_cache_dir', default_value='~/aisense/rover/depth_models'),
        DeclareLaunchArgument('rviz', default_value='true'),

        Node(package='robot_state_publisher', executable='robot_state_publisher',
             parameters=[{'robot_description': robot_description, 'use_sim_time': sim_time}]),
        Node(package='rover4ws_hardware', executable='camera_node.py', name='camera',
             output='screen', parameters=[{
                 'source': cfg('source'), 'calibration_file': cfg('calibration_file'),
                 'rtsp_transport': cfg('rtsp_transport'),
                 'hfov': ParameterValue(cfg('hfov'), value_type=float), 'rotate': cfg('rotate'),
                 'capture_width': ParameterValue(cfg('width'), value_type=int),
                 'capture_height': ParameterValue(cfg('height'), value_type=int),
                 'width': ParameterValue(cfg('width'), value_type=int),
                 'height': ParameterValue(cfg('height'), value_type=int)}]),
        Node(package='rover4ws_hardware', executable='esp32_bridge.py', output='screen',
             parameters=[{'use_sim_time': sim_time, 'link': cfg('link'),
                          'min_speed': 0.02}]),
        Node(package='robot_localization', executable='ekf_node', name='ekf_filter_node',
             output='screen', parameters=[ekf_params]),
        Node(package='rover4ws_perception', executable='depth_node.py', output='screen',
             parameters=[{'use_sim_time': sim_time, 'source': 'model',
                          'model_name': cfg('model_name'), 'model_cache_dir': cfg('model_cache_dir'),
                          'model_offline': True, 'base_frame': 'base_footprint',
                          'input_width': 392, 'input_height': 280,
                          'fit_min_inlier_fraction': 0.25}]),
        Node(package='rover4ws_perception', executable='visual_odometry.py', output='screen',
             parameters=[{'use_sim_time': sim_time, 'base_frame': 'base_footprint'}]),
        # Delay Nav2 startup for the depth model cold start, then allow services
        # to appear before lifecycle activation.
        TimerAction(period=18.0, actions=navigation),
        TimerAction(period=75.0, actions=[
            Node(package='nav2_lifecycle_manager', executable='lifecycle_manager',
                 name='lifecycle_manager_nav', output='screen', parameters=[{
                     'use_sim_time': sim_time, 'autostart': True, 'node_names': nav_nodes}]),
            Node(package='rover4ws_navigation', executable='safety_gate.py', output='screen',
                 parameters=[{'use_sim_time': sim_time,
                              'perception_topic': '/perception/obstacles',
                              'forward_stop_topics': ['/perception/obstacles'],
                              'forward_stop': True, 'forward_stop_x': [0.44, 0.84],
                              'forward_stop_half_width': 0.36}]),
            Node(package='rover4ws_rgb_navigation', executable='goal_manager.py', output='screen',
                 parameters=[{'use_sim_time': sim_time, 'max_heading_diff': 3.141592653589793}]),
        ]),
        Node(package='rviz2', executable='rviz2', output='log',
             condition=IfCondition(cfg('rviz')),
             arguments=['-d', PathJoinSubstitution([nav_pkg, 'rviz', 'depth_prototype.rviz'])],
             parameters=[{'use_sim_time': sim_time}]),
    ])
