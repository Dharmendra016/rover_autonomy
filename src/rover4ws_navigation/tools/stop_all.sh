#!/bin/bash
# Stop every simulation / navigation process started by the launch files or test scripts.
for pid in $(pgrep -f "suite_rgb|run_scenario|goals.sh|nav_test|safety_test|eval_|gzserver|gzclient|ros2 launch|rover4ws_|controller_server|planner_server|bt_navigator|behavior_server|collision_monitor|lifecycle_manager|ekf_node|robot_state_pub|rgb_perception|steering_planner|goal_manager|local_map_node|safety_gate|four_ws|wheel_odometry|depth_node|visual_odometry|spawner|rviz2"); do
  [ "$pid" != "$$" ] && [ "$pid" != "$PPID" ] && kill -9 "$pid" 2>/dev/null
done
sleep 1
pgrep -af "gzserver|ros2 launch" | grep -v pgrep || echo "all stopped"
