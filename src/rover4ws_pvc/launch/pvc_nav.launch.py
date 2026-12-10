"""PVC rover: one camera -> depth + objects -> RTAB-Map SLAM -> Nav2 -> safety -> ESP32.

Real rover (stop rover-teleop first: sudo systemctl stop rover-teleop rover-camrec):
    ros2 launch rover4ws_pvc pvc_nav.launch.py link:=wifi          # drives the motors
    ros2 launch rover4ws_pvc pvc_nav.launch.py                     # link:=none - dry run, no motors
Headless simulation (no camera, no rover - tests planning, recoveries, collisions):
    ros2 launch rover4ws_pvc pvc_nav.launch.py sim:=true world:=clutter
Goals:
    ros2 run rover4ws_pvc go.py 2.0 0.5          # x forward, y left (m), in the map frame
    ros2 topic pub --once /rover/estop std_msgs/Bool "{data: true}"

Command chain: controller_server -> /cmd_vel_nav -> velocity_smoother -> /cmd_vel_smoothed
  -> collision_monitor (slow zone) -> /cmd_vel_safe -> safety_gate (stale camera = stop,
  close obstacle = no forward) -> /cmd_vel -> esp32_bridge (or pvc_sim)
"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, GroupAction, TimerAction
from launch.conditions import IfCondition, UnlessCondition
from launch.substitutions import Command, LaunchConfiguration, PathJoinSubstitution, PythonExpression
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    cfg = LaunchConfiguration
    pvc = FindPackageShare('rover4ws_pvc')
    hw = FindPackageShare('rover4ws_hardware')
    desc = FindPackageShare('rover4ws_description')
    nav_params = PathJoinSubstitution([pvc, 'config', 'pvc_nav2.yaml'])
    ekf_params = PathJoinSubstitution([pvc, 'config', 'ekf_pvc.yaml'])
    sim = IfCondition(cfg('sim'))
    real = UnlessCondition(cfg('sim'))
    robot_description = ParameterValue(Command([
        'xacro ', PathJoinSubstitution([desc, 'urdf', 'pvc_rover.urdf.xacro']), ' use_sim:=false',
        ' cam_z:=', cfg('cam_z'), ' cam_pitch:=', cfg('cam_pitch')]), value_type=str)

    to_nav = [('cmd_vel', 'cmd_vel_nav')]
    known = IfCondition(cfg('known_map'))
    classic = UnlessCondition(cfg('known_map'))

    def R(relaxed_value, normal_value):
        """relaxed:=true (prototype testing, someone at the rover) vs normal value."""
        return ParameterValue(PythonExpression([repr(relaxed_value), " if '", cfg('relaxed'), "' == 'true' else ",
                                                repr(normal_value)]), value_type=type(normal_value))

    def nav_stack(params, bt_file, known_space, reactive=False):
        """Nav2 + safety chain. known_space: vineyard-style known-free map + speed governor
        (freespace_node -> local_map_node -> costmaps; smoother -> governor -> safety_gate);
        otherwise the original STVL costmaps + collision_monitor.
        reactive (2026-12-04, planner:=reactive): pvc_navigator (direction selection on the
        drivability map, turn-then-go, back-up along driven ground) replaces bt_navigator +
        controller_server (MPPI) + behavior_server; Nav2's planner_server makes the global path."""
        if reactive:
            names = ['planner_server', 'velocity_smoother']
        else:
            names = ['controller_server', 'planner_server', 'behavior_server', 'bt_navigator', 'velocity_smoother']
        if not known_space:
            names.append('collision_monitor')
        bt = PathJoinSubstitution([pvc, 'behavior_trees', bt_file])
        if reactive:
            nodes = [
                Node(package='rover4ws_navigation', executable='pvc_navigator.py', name='pvc_navigator',
                     output='screen', remappings=to_nav,
                     parameters=[{'body_pad': R(0.04, 0.07), 'spin_pad': R(0.03, 0.05),
                                  'stuck_time': R(12.0, 20.0), 'blocked_timeout': R(90.0, 25.0),
                                  'progress_timeout': R(180.0, 90.0), 'reverse_unknown': R(0.5, 0.25)}]),
            ]
        else:
            nodes = [
                Node(package='nav2_controller', executable='controller_server', output='screen',
                     parameters=[params], remappings=to_nav),
                Node(package='nav2_behaviors', executable='behavior_server', name='behavior_server',
                     output='screen', parameters=[params], remappings=to_nav),
                Node(package='nav2_bt_navigator', executable='bt_navigator', name='bt_navigator',
                     output='screen', parameters=[params, {'default_nav_to_pose_bt_xml': bt,
                                                           'default_nav_through_poses_bt_xml': bt}]),
            ]
        nodes += [
            Node(package='nav2_planner', executable='planner_server', name='planner_server',
                 output='screen', parameters=[params]),
            Node(package='nav2_velocity_smoother', executable='velocity_smoother', name='velocity_smoother',
                 output='screen', parameters=[params],
                 remappings=[('cmd_vel', 'cmd_vel_nav'), ('cmd_vel_smoothed', 'cmd_vel_smoothed')]),
            Node(package='nav2_lifecycle_manager', executable='lifecycle_manager', name='lifecycle_manager_nav',
                 output='screen', parameters=[{'autostart': True, 'node_names': names, 'bond_timeout': 0.0}]),
            # 2026-12-09: finishes the bringup if lifecycle_manager hangs on a lost reply (no global path)
            Node(package='rover4ws_navigation', executable='lifecycle_guard.py', name='lifecycle_guard',
                 output='screen', parameters=[{'node_names': names}]),
            Node(package='rover4ws_rgb_navigation', executable='goal_manager.py', output='screen',
                 parameters=[{'max_heading_diff': 3.141592653589793, 'close_enough': 0.8,
                              'snap_radius': 0.8,
                              'max_goal_distance': 18.0 if known_space else 7.5}]),  # global window 40 / 16 m
        ]
        if known_space:
            nodes += [
                Node(package='rover4ws_navigation', executable='speed_governor.py', name='speed_governor',
                     output='screen', parameters=[{'body_pad': R(0.03, 0.05), 'spot_pad': R(0.02, 0.03),
                                              'reverse_unknown': R(0.5, 0.25)}],
                     remappings=[('cmd_vel_gov', 'cmd_vel_safe')] +
                     ([('/plan', '/navigator/path')] if reactive else [])),   # the path being followed
                Node(package='rover4ws_navigation', executable='safety_gate.py', output='screen',
                     parameters=[{'perception_topic': '/perception/obstacles',
                                  'perception_timeout': R(1.5, 0.7), 'stale_stop': R(5.0, 2.0),
                                  'forward_stop': False}]),
            ]
        else:
            nodes += [
                Node(package='nav2_collision_monitor', executable='collision_monitor', name='collision_monitor',
                     output='screen', parameters=[params]),
                Node(package='rover4ws_navigation', executable='safety_gate.py', output='screen',
                     parameters=[{'perception_topic': '/perception/obstacles',
                                  'perception_timeout': 0.7,
                                  'forward_stop': True,
                                  'forward_stop_topics': ['/perception/obstacles', '/perception/dynamic'],
                                  'forward_stop_x': [0.44, 0.76],     # bumper at 0.432 m (34 in long): stop within ~0.33 m
                                  'forward_stop_half_width': 0.36,
                                  'forward_stop_min_points': 6}]),
            ]
        return nodes

    reactive = IfCondition(PythonExpression(["'", cfg('known_map'), "' == 'true' and '", cfg('planner'), "' == 'reactive'"]))
    mppi = IfCondition(PythonExpression(["'", cfg('known_map'), "' == 'true' and '", cfg('planner'), "' != 'reactive'"]))
    known_yaml = PathJoinSubstitution([pvc, 'config', 'pvc_nav2_known.yaml'])
    navigation = [
        GroupAction(condition=reactive, actions=nav_stack(known_yaml, 'pvc_navigate_known.xml', True, True)),
        GroupAction(condition=mppi, actions=nav_stack(known_yaml, 'pvc_navigate_known.xml', True)),
        GroupAction(condition=classic, actions=nav_stack(nav_params, 'pvc_navigate.xml', False)),
    ]
    # known-free map: runs from the start (before Nav2) so the costmaps have a map at activation
    known_map = GroupAction(condition=known, actions=[
        Node(package='rover4ws_navigation', executable='freespace_node.py', name='freespace',
             output='screen'),
        Node(package='rover4ws_navigation', executable='local_map_node.py', name='local_map',
             output='screen'),
    ])

    rtabmap_common = {
        'frame_id': 'base_footprint', 'odom_frame_id': 'odom', 'wait_for_transform': 0.5,
        'approx_sync': True, 'approx_sync_max_interval': 0.05, 'queue_size': 10, 'qos': 2,
        'Reg/Force3DoF': 'true', 'Vis/MaxDepth': '4.0', 'Vis/MinInliers': '12',
        'Vis/FeatureType': '8', 'Vis/MaxFeatures': '600', 'GFTT/MinDistance': '7',
        'Vis/CorType': '0', 'Vis/EstimationType': '1',
    }
    rgbd_remap = [('rgb/image', '/camera/image_raw'), ('rgb/camera_info', '/perception/camera_info'),
                  ('depth/image', '/perception/depth')]
    slam = [
        # visual odometry from camera + predicted depth (frame-to-map); TF is the EKF's job
        Node(package='rtabmap_odom', executable='rgbd_odometry', name='rgbd_odometry', output='screen',
             parameters=[{**rtabmap_common, 'publish_tf': False, 'publish_null_when_lost': False,
                          'Odom/Strategy': '0', 'Odom/ResetCountdown': '1', 'OdomF2M/MaxSize': '1500',
                          'Odom/KeyFrameThr': '0.4', 'approx_sync': False}],
             remappings=rgbd_remap + [('odom', '/vo/odom')]),
        # SLAM: loop closure + occupancy grid (from the perception clouds, ground already removed)
        Node(package='rtabmap_slam', executable='rtabmap', name='rtabmap', output='screen',
             arguments=['-d'] if True else [],
             parameters=[{**rtabmap_common, 'subscribe_depth': True, 'subscribe_rgb': True,
                          'subscribe_scan_cloud': True, 'map_always_update': True,
                          'database_path': '~/rover_runs/rtabmap.db',
                          'Rtabmap/DetectionRate': '1', 'RGBD/LinearUpdate': '0.10',
                          'RGBD/AngularUpdate': '0.10', 'RGBD/OptimizeMaxError': '3.0',
                          'Mem/STMSize': '20', 'Kp/MaxFeatures': '400',
                          'Grid/Sensor': '0', 'Grid/RangeMax': '4.0', 'Grid/CellSize': '0.05',
                          'Grid/MaxGroundHeight': '0.05', 'Grid/MaxObstacleHeight': '1.0',
                          'Grid/NormalsSegmentation': 'false', 'Grid/RayTracing': 'true',
                          'Grid/3D': 'false', 'Grid/FootprintLength': '0.8', 'Grid/FootprintWidth': '0.7'}],
             remappings=rgbd_remap + [('odom', '/odometry/filtered'), ('scan_cloud', '/perception/points'),
                                      ('map', '/map')]),
    ]

    return LaunchDescription([
        DeclareLaunchArgument('sim', default_value='false'),
        DeclareLaunchArgument('world', default_value='lane'),
        DeclareLaunchArgument('link', default_value='none',
                              description='none = dry run (no motors) | wifi | bt | auto'),
        DeclareLaunchArgument('source', default_value='rtsp://10.42.0.50:554'),
        DeclareLaunchArgument('cam_z', default_value='0.381'),   # 15 in lens height, measured 2026-12-03
        DeclareLaunchArgument('cam_pitch', default_value='0.35'),   # ~20 deg down: floor fit 2026-12-03 (13.2 + 7.0 deg)
        DeclareLaunchArgument('camera_latency', default_value='0.40'),
        DeclareLaunchArgument('slam', default_value='false',
                              description='true = RTAB-Map SLAM map + VO (unreliable with this camera); false = ground VO, no map'),
        DeclareLaunchArgument('rtsp_transport', default_value='udp', description='udp | tcp'),
        DeclareLaunchArgument('record', default_value='true',
                              description='true = record perception + decisions to ~/rover_runs/runs/<time> (run_recorder)'),
        DeclareLaunchArgument('known_map', default_value='true',
                              description='true = known-free map + speed governor (2026-12-03); false = old STVL stack'),
        DeclareLaunchArgument('relaxed', default_value='false',
                              description='true = looser safety for prototype tests WITH SOMEONE AT THE ROVER: '
                                          'smaller body padding, stale camera tolerated 1.5 s (slow to 5 s), '
                                          'navigator keeps trying recoveries 90 s instead of 25 s'),
        DeclareLaunchArgument('planner', default_value='reactive',
                              description='reactive = pvc_navigator direction selection (2026-12-04); '
                                          'mppi = Nav2 bt_navigator + MPPI (known_map only)'),
        DeclareLaunchArgument('imu', default_value='true',
                              description='true = gyro yaw rate from the ESP32 MPU6500 into the EKF'),

        Node(package='robot_state_publisher', executable='robot_state_publisher',
             parameters=[{'robot_description': robot_description}]),
        Node(package='robot_localization', executable='ekf_node', name='ekf_filter_node',
             output='screen', parameters=[ekf_params]),

        # ---------------- real rover
        GroupAction(condition=real, actions=[
            Node(package='rover4ws_hardware', executable='camera_node.py', name='camera', output='screen',
                 parameters=[{'source': cfg('source'), 'rtsp_transport': cfg('rtsp_transport'),
                              'capture_width': 640, 'capture_height': 360, 'width': 640, 'height': 360,
                              'lens_file': PathJoinSubstitution([hw, 'config', 'amb82_lens.yaml']),
                              'latency': ParameterValue(cfg('camera_latency'), value_type=float),
                              'max_age': 0.3, 'rate': 30.0}]),
            Node(package='rover4ws_perception', executable='perception_node.py', name='perception',
                 output='screen', parameters=[{'input_width': 518, 'input_height': 294}]),
            Node(package='rover4ws_hardware', executable='esp32_bridge.py', name='esp32_bridge',
                 output='screen', parameters=[{'link': cfg('link'), 'max_speed': 0.5,    # max_pwm 250 rebooted the ESP32 (12-03): firmware soft start since 12-04
                                               'imu': ParameterValue(cfg('imu'), value_type=bool),
                                               # chip-axis gravity measured standing still on the floor
                                               # 2026-12-03 (90 s, 50 Hz): mount tilt 5.9 deg. Fixed here so
                                               # starting on a slope is not mistaken for mount tilt.
                                               # Re-measure if the MPU is moved (~/rover_runs/imu_cal).
                                               'imu_gravity': [-1.031, -0.187, 10.213]}]),
            GroupAction(condition=IfCondition(cfg('slam')), actions=slam),
            Node(package='rover4ws_perception', executable='ground_vo_node.py', name='ground_vo',
                 output='screen', condition=UnlessCondition(cfg('slam'))),
            # without SLAM: map = odom
            Node(package='tf2_ros', executable='static_transform_publisher',
                 condition=UnlessCondition(cfg('slam')),
                 arguments=['--frame-id', 'map', '--child-frame-id', 'odom']),
        ]),
        # ---------------- simulation
        Node(package='rover4ws_hardware', executable='pvc_sim.py', name='pvc_sim', output='screen',
             condition=sim, parameters=[{'world': cfg('world'),
                                         'imu': ParameterValue(cfg('imu'), value_type=bool)}]),

        known_map,
        # what the rover perceives and decides, for analysis + video (tools/render_run.py)
        Node(package='rover4ws_navigation', executable='run_recorder.py', name='run_recorder', output='screen',
             condition=IfCondition(cfg('record')),
             parameters=[{'mode': PythonExpression(["'sim' if '", cfg('sim'), "' == 'true' else ('dry' if '",
                                                    cfg('link'), "' == 'none' else 'real')"]),
                          'config_dir': PathJoinSubstitution([pvc, 'config'])}]),
        TimerAction(period=6.0, actions=navigation),
    ])
