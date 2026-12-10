#!/bin/bash
# Build the workspace (also restores executable bits of scripts edited from Windows).
source /opt/ros/humble/setup.bash
cd ~/ros2_ws && colcon build --symlink-install 2>&1 | grep -E "Summary|Failed|rror"
