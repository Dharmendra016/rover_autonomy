"""Monocular-inertial ORB-SLAM3 evaluation. Requires camera, IMU, robot_state_publisher."""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    share = FindPackageShare('rover4ws_localization')
    slam = FindPackageShare('orb_slam3')
    return LaunchDescription([
        DeclareLaunchArgument('image_topic', default_value='/camera/image_raw'),
        DeclareLaunchArgument('camera_info_topic', default_value='/camera/camera_info'),
        DeclareLaunchArgument('imu_topic', default_value='/imu/data'),
        DeclareLaunchArgument('trajectory_file', default_value='/tmp/rover_orbslam3'),
        Node(package='orb_slam3_ros', executable='ros_node', name='orb_slam3',
             output='screen', parameters=[
                 PathJoinSubstitution([share, 'config', 'orb_slam3_mono_imu.yaml']),
                 {'vocabulary_file': PathJoinSubstitution([slam, 'vocabulary', 'ORBvoc.bin']),
                  'trajectory_file': LaunchConfiguration('trajectory_file')}],
             remappings=[('~/rgb/image_raw', LaunchConfiguration('image_topic')),
                         ('~/rgb/camera_info', LaunchConfiguration('camera_info_topic')),
                         ('~/imu', LaunchConfiguration('imu_topic'))]),
    ])
