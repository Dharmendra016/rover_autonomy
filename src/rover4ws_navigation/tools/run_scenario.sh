#!/bin/bash
# Start a launch file headless, wait, run a test command against it, then stop everything.
#
#   run_scenario.sh "<package> <launch file> [args]" "<test command>" [warm-up seconds]
#
# Example:
#   ./run_scenario.sh "rover4ws_rgb_navigation rgb_prototype.launch.py gui:=false rviz:=false" \
#                     "python3 nav_test.py --world stone_yard --x 14 --y 0" 45
# The launch output goes to /tmp/launch.log.
source /opt/ros/humble/setup.bash
source ~/ros2_ws/install/setup.bash
TOOLS="$(cd "$(dirname "$0")" && pwd)"

cleanup() {
  # never kill this script or its parent (their command lines contain the patterns)
  for pid in $(pgrep -f "gzserver|gzclient|ros2 launch|rover4ws_|controller_server|planner_server|bt_navigator|behavior_server|collision_monitor|lifecycle_manager|ekf_node|robot_state_pub|depth_node|visual_odometry|safety_gate|four_ws|wheel_odometry|rgb_perception|steering_planner|spawner|rviz2"); do
    [ "$pid" != "$$" ] && [ "$pid" != "$PPID" ] && kill -9 "$pid" 2>/dev/null
  done
}
cleanup; sleep 2
ros2 launch $1 > /tmp/launch.log 2>&1 &
sleep "${3:-45}"
cd "$TOOLS" && timeout 600 bash -c "$2"
cleanup
echo "--- launch log errors:"
grep -E "ERROR|Traceback|died" /tmp/launch.log | grep -vE "ExternalShutdown|exit code -9|exit code -2" | head -10
