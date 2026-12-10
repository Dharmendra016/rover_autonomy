"""
aisense PVC skid-steer rover - RGB-only autonomy. One launch file for the simulation and the real robot.

  Simulation (laptop):
    ros2 launch rover4ws_rgb_navigation pvc_rover.launch.py sim:=true [world:=stone_yard]

  Real rover (Jetson) - first stop the services that hold the ESP32 link and the camera:
    sudo systemctl stop rover-teleop rover-follow rover-remote-control rover-camrec
    ros2 launch rover4ws_rgb_navigation pvc_rover.launch.py source:=usb link:=wifi
    ros2 launch rover4ws_rgb_navigation pvc_rover.launch.py link:=none     # dry run: motors untouched

Then:  ros2 run rover4ws_rgb_navigation go_to.py --forward 3     (or RViz 2D Goal Pose)

Nodes
  sim:=true   Gazebo (skid-steer plugin drives the wheels from /cmd_vel) + esp32_bridge in dry run
  sim:=false  camera_node (USB / RTSP / HTTP)  + esp32_bridge (Wi-Fi / Bluetooth / serial)
  both        robot_state_publisher, EKF (cmd_odom + visual odometry), rgb_perception,
              local_map_node, Nav2 (SmacPlanner2D + MPPI DiffDrive), collision_monitor,
              safety_gate, goal_manager [, RViz]

Command chain: Nav2 -> /cmd_vel_nav -> collision_monitor -> /cmd_vel_safe -> safety_gate -> /cmd_vel
               -> esp32_bridge -> "M<l>,<r>" -> ESP32 (firmware stops after 500 ms without commands)
"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, GroupAction, IncludeLaunchDescription, TimerAction
from launch.conditions import IfCondition, UnlessCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import Command, LaunchConfiguration, PathJoinSubstitution, PythonExpression
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare
from nav2_common.launch import RewrittenYaml


def generate_launch_description():
    cfg = LaunchConfiguration
    rgb = FindPackageShare('rover4ws_rgb_navigation')
    sim = cfg('sim')
    is_sim, is_real = IfCondition(sim), UnlessCondition(sim)
    sim_time = PythonExpression(["'", sim, "' == 'true'"])
    st = {'use_sim_time': sim_time}

    def yaml(pkg, name):
        return RewrittenYaml(source_file=PathJoinSubstitution([FindPackageShare(pkg), 'config', name]),
                             param_rewrites={'use_sim_time': sim_time}, convert_types=True)

    nav_params = yaml('rover4ws_rgb_navigation', 'rgb_skid_nav2.yaml')
    robot_description = ParameterValue(Command([
        'xacro ', PathJoinSubstitution([FindPackageShare('rover4ws_description'), 'urdf', 'pvc_rover.urdf.xacro']),
        ' use_sim:=', sim]), value_type=str)
    to_nav = [('cmd_vel', 'cmd_vel_nav')]
    nav_nodes = ['controller_server', 'planner_server', 'behavior_server', 'bt_navigator', 'collision_monitor']

    simulation = GroupAction(condition=is_sim, actions=[
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(PathJoinSubstitution(
                [FindPackageShare('gazebo_ros'), 'launch', 'gazebo.launch.py'])),
            launch_arguments={'world': PathJoinSubstitution(
                [FindPackageShare('rover4ws_gazebo'), 'worlds', [cfg('world'), '.world']]),
                'gui': cfg('gui')}.items()),
        Node(package='gazebo_ros', executable='spawn_entity.py', output='screen',
             arguments=['-topic', 'robot_description', '-entity', 'pvc_rover',
                        '-x', cfg('x'), '-y', cfg('y'), '-z', '0.03', '-Y', cfg('yaw')]),
    ])
    hardware = GroupAction(condition=is_real, actions=[
        Node(package='rover4ws_hardware', executable='camera_node.py', name='camera', output='screen',
             parameters=[{'source': cfg('source'), 'calibration_file': cfg('calibration_file'),
                          'hfov': ParameterValue(cfg('hfov'), value_type=float), 'rotate': cfg('rotate'),
                          'capture_width': ParameterValue(cfg('width'), value_type=int),
                          'capture_height': ParameterValue(cfg('height'), value_type=int),
                          'width': ParameterValue(cfg('width'), value_type=int),
                          'height': ParameterValue(cfg('height'), value_type=int)}]),
    ])
    navigation = [
        Node(package='rover4ws_rgb_navigation', executable='local_map_node.py', output='screen',
             parameters=[st]),
        Node(package='nav2_controller', executable='controller_server', output='screen',
             parameters=[nav_params], remappings=to_nav),
        Node(package='nav2_planner', executable='planner_server', name='planner_server', output='screen',
             parameters=[nav_params]),
        Node(package='nav2_behaviors', executable='behavior_server', name='behavior_server', output='screen',
             parameters=[nav_params], remappings=to_nav),
        Node(package='nav2_bt_navigator', executable='bt_navigator', name='bt_navigator', output='screen',
             parameters=[nav_params, {
                 'default_nav_to_pose_bt_xml': PathJoinSubstitution([rgb, 'behavior_trees', 'navigate_4ws.xml']),
                 'default_nav_through_poses_bt_xml': PathJoinSubstitution(
                     [rgb, 'behavior_trees', 'navigate_through_poses_4ws.xml'])}]),
        Node(package='nav2_collision_monitor', executable='collision_monitor', name='collision_monitor',
             output='screen', parameters=[nav_params]),
        Node(package='nav2_lifecycle_manager', executable='lifecycle_manager', name='lifecycle_manager_nav',
             output='screen', parameters=[{'use_sim_time': sim_time, 'autostart': True,
                                           'node_names': nav_nodes}]),
        Node(package='rover4ws_navigation', executable='safety_gate.py', output='screen',
             parameters=[{'use_sim_time': sim_time, 'perception_topic': '/rgb/obstacles',
                          'forward_stop': True, 'forward_stop_x': [0.44, 0.84],
                          'forward_stop_half_width': 0.36}]),
        Node(package='rover4ws_rgb_navigation', executable='goal_manager.py', output='screen',
             parameters=[st]),
    ]

    return LaunchDescription([
        DeclareLaunchArgument('sim', default_value='false', description='true = Gazebo, false = real rover'),
        DeclareLaunchArgument('link', default_value='auto',
                              description='ESP32: auto | wifi | IP:port | bt | MAC | /dev/ttyUSB0 | none (dry run)'),
        DeclareLaunchArgument('source', default_value='usb',
                              description='camera: usb | /dev/videoN | rtsp://... | http://127.0.0.1:8081/'),
        DeclareLaunchArgument('calibration_file', default_value='', description='camera_calibration ost.yaml'),
        DeclareLaunchArgument('rotate', default_value='none', description='none | cw | ccw | 180'),
        DeclareLaunchArgument('width', default_value='640', description='camera image width (AMB82: 640)'),
        DeclareLaunchArgument('height', default_value='480', description='camera image height (AMB82: 360)'),
        DeclareLaunchArgument('hfov', default_value='1.22',
                              description='camera horizontal field of view, rad (used without a calibration file)'),
        DeclareLaunchArgument('seg_model', default_value='nvidia/segformer-b2-finetuned-ade-512-512'),
        DeclareLaunchArgument('world', default_value='stone_yard'),
        DeclareLaunchArgument('gui', default_value='true'),
        DeclareLaunchArgument('rviz', default_value='false'),
        DeclareLaunchArgument('x', default_value='0.0'),
        DeclareLaunchArgument('y', default_value='0.0'),
        DeclareLaunchArgument('yaw', default_value='0.0'),

        Node(package='robot_state_publisher', executable='robot_state_publisher',
             parameters=[{'robot_description': robot_description, 'use_sim_time': sim_time}]),
        simulation,
        hardware,
        # in simulation the bridge runs dry (Gazebo drives the wheels) but still provides /cmd_odom
        Node(package='rover4ws_hardware', executable='esp32_bridge.py', output='screen',
             parameters=[st, {'link': PythonExpression(["'none' if '", sim, "' == 'true' else '", cfg('link'), "'"])}]),
        Node(package='robot_localization', executable='ekf_node', name='ekf_filter_node',
             parameters=[yaml('rover4ws_localization', 'ekf_skid.yaml')]),
        Node(package='rover4ws_rgb_perception', executable='rgb_perception_node.py', output='screen',
             parameters=[st, {'seg_model': cfg('seg_model')}]),
        TimerAction(period=25.0, actions=navigation),
        Node(package='rviz2', executable='rviz2', output='log', condition=IfCondition(cfg('rviz')),
             arguments=['-d', PathJoinSubstitution([rgb, 'rviz', 'rgb_prototype.rviz'])],
             parameters=[st]),
    ])
