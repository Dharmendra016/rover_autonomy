"""
RGB-only prototype: Gazebo + 4WS control + localization (wheels + IMU + ground-flow VO)
+ RGB perception (SegFormer, YOLO, corridor, optical flow) + steering-aware planner + RViz.

  ros2 launch rover4ws_rgb_navigation rgb_prototype.launch.py [world:=stone_yard]
  -> RViz "2D Goal Pose", drag the arrow in the direction of travel.

The previous Depth Anything V2 prototype is unchanged:
  ros2 launch rover4ws_navigation prototype.launch.py   (git tag v0.1-depth-anything)
"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, GroupAction, IncludeLaunchDescription, TimerAction
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution, PythonExpression
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def include(pkg, name, args):
    # scoped: arguments given to an include must not leak back into this file
    return GroupAction(scoped=True, actions=[IncludeLaunchDescription(
        PythonLaunchDescriptionSource(PathJoinSubstitution([FindPackageShare(pkg), 'launch', name])),
        launch_arguments=args.items())])


def generate_launch_description():
    cfg = LaunchConfiguration
    pkg = FindPackageShare('rover4ws_rgb_navigation')
    use_mppi = IfCondition(PythonExpression(["'", cfg('planner'), "' == 'mppi'"]))
    use_arcs = IfCondition(PythonExpression(["'", cfg('planner'), "' == 'arcs'"]))
    to_nav = [('cmd_vel', 'cmd_vel_nav')]

    # ---- planner:=mppi (default): Nav2 bt_navigator + Smac Hybrid-A* + MPPI (Ackermann)
    mppi_params = PathJoinSubstitution([pkg, 'config', 'rgb_mppi_nav2.yaml'])
    mppi_nodes = ['controller_server', 'planner_server', 'behavior_server', 'bt_navigator',
                  'collision_monitor']
    mppi = GroupAction(condition=use_mppi, actions=[
        Node(package='rover4ws_rgb_navigation', executable='local_map_node.py', output='screen',
             parameters=[{'use_sim_time': True}]),
        Node(package='nav2_controller', executable='controller_server', output='screen',
             parameters=[mppi_params], remappings=to_nav),
        Node(package='nav2_planner', executable='planner_server', name='planner_server',
             output='screen', parameters=[mppi_params]),
        Node(package='nav2_behaviors', executable='behavior_server', name='behavior_server',
             output='screen', parameters=[mppi_params], remappings=to_nav),
        Node(package='nav2_bt_navigator', executable='bt_navigator', name='bt_navigator',
             output='screen', parameters=[mppi_params, {
                 'default_nav_to_pose_bt_xml': PathJoinSubstitution(
                     [pkg, 'behavior_trees', 'navigate_4ws.xml']),
                 'default_nav_through_poses_bt_xml': PathJoinSubstitution(
                     [pkg, 'behavior_trees', 'navigate_through_poses_4ws.xml'])}]),
        Node(package='nav2_collision_monitor', executable='collision_monitor',
             name='collision_monitor', output='screen', parameters=[mppi_params]),
        Node(package='nav2_lifecycle_manager', executable='lifecycle_manager',
             name='lifecycle_manager_rgb', output='screen',
             parameters=[{'use_sim_time': True, 'autostart': True, 'node_names': mppi_nodes}]),
    ])

    # ---- planner:=arcs: the hand-written steering-aware arc planner (v0.2)
    arcs_params = PathJoinSubstitution([pkg, 'config', 'rgb_nav2.yaml'])
    arcs = GroupAction(condition=use_arcs, actions=[
        Node(package='nav2_planner', executable='planner_server', name='planner_server',
             output='screen', parameters=[arcs_params]),
        Node(package='nav2_collision_monitor', executable='collision_monitor',
             name='collision_monitor', output='screen', parameters=[arcs_params]),
        Node(package='nav2_lifecycle_manager', executable='lifecycle_manager',
             name='lifecycle_manager_rgb', output='screen',
             parameters=[{'use_sim_time': True, 'autostart': True,
                          'node_names': ['planner_server', 'collision_monitor']}]),
        Node(package='rover4ws_rgb_navigation', executable='steering_planner.py', output='screen',
             parameters=[{'use_sim_time': True}]),
    ])

    nav = [
        mppi, arcs,
        Node(package='rover4ws_navigation', executable='safety_gate.py', output='screen',
             parameters=[{'use_sim_time': True, 'perception_topic': '/rgb/obstacles'}]),
        Node(package='rover4ws_rgb_navigation', executable='goal_manager.py', output='screen',
             parameters=[{'use_sim_time': True}]),
    ]
    return LaunchDescription([
        DeclareLaunchArgument('planner', default_value='mppi',
                              description="'mppi' = Nav2 MPPI (Ackermann), 'arcs' = v0.2 arc planner"),
        DeclareLaunchArgument('world', default_value='stone_yard',
                              description='test_yard | stone_yard'),
        DeclareLaunchArgument('use_vo', default_value='true'),
        DeclareLaunchArgument('gui', default_value='true'),
        DeclareLaunchArgument('rviz', default_value='true'),
        DeclareLaunchArgument('x', default_value='0.0'),
        DeclareLaunchArgument('y', default_value='0.0'),
        DeclareLaunchArgument('yaw', default_value='0.0'),

        include('rover4ws_gazebo', 'sim.launch.py', {
            'gui': cfg('gui'), 'rviz': 'false', 'gt_depth': 'false',
            'world': PathJoinSubstitution([FindPackageShare('rover4ws_gazebo'), 'worlds',
                                           [cfg('world'), '.world']]),
            'x': cfg('x'), 'y': cfg('y'), 'yaw': cfg('yaw')}),
        include('rover4ws_localization', 'localization.launch.py', {'use_vo': cfg('use_vo')}),
        Node(package='rover4ws_rgb_perception', executable='rgb_perception_node.py',
             output='screen', parameters=[{'use_sim_time': True}]),
        TimerAction(period=8.0, actions=nav),
        Node(package='rviz2', executable='rviz2', output='log',
             arguments=['-d', PathJoinSubstitution([pkg, 'rviz', 'rgb_prototype.rviz'])],
             parameters=[{'use_sim_time': True}], condition=IfCondition(cfg('rviz'))),
    ])
