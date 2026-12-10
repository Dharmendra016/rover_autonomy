#!/bin/bash
# Stop EVERY rover ROS process (2026-12-04). The old ~/rover_runs/stop.sh missed run_recorder,
# freespace, local_map, speed_governor, ground_vo, goal_manager ... - an orphaned run_recorder then
# kept recording into the next launch (duplicate run folders of 2026-12-03).
# Motors first: esp32_bridge sends M0,0 on SIGINT. Bracket patterns never match this script.
# 2026-12-09: afterwards the latest recording is turned into videos in the background
# (render_run.py: run.mp4 + route.png + summary.txt; render_views.py: videos/1_camera ... 5_combined).
# NO_VIDEOS=1 skips that.
PAT='[r]over4ws_ws/install/|[/]opt/ros/humble/lib/(nav2_|robot_localization|robot_state_publisher|tf2_ros|rtabmap)|[r]os2 launch rover4ws|[r]os2 run rover4ws|[g]o\.py|[p]vc_navigator|[r]un_recorder|[p]erception_node|[c]amera_node|[e]sp32_bridge|[p]vc_sim'
pkill -INT -f '[e]sp32_bridge' 2>/dev/null
# the old web dashboard / camera services start at boot and take the ESP32's single TCP slot:
# the bridge and the dashboard then kick each other off every second (2026-12-04)
sudo -n systemctl kill -s KILL rover-teleop 2>/dev/null
sudo -n systemctl stop rover-teleop rover-camrec rover-follow rover-remote-control 2>/dev/null
sleep 0.5
pkill -INT -f "$PAT" 2>/dev/null
for i in $(seq 20); do pgrep -f "$PAT" >/dev/null || break; sleep 0.5; done
pkill -TERM -f "$PAT" 2>/dev/null
sleep 1
pkill -KILL -f "$PAT" 2>/dev/null
left=$(pgrep -af "$PAT" | grep -v pgrep)
[ -n "$left" ] && { echo "still running:"; echo "$left"; exit 1; }
echo "rover stack stopped"

RUN=$(readlink -f ~/rover_runs/runs/latest 2>/dev/null)
TOOLS=$HOME/Downloads/rover4ws_ws/src/rover4ws_navigation/tools
if [ -z "$NO_VIDEOS" ] && [ -n "$RUN" ] && [ -s "$RUN/telemetry.jsonl" ] && [ ! -d "$RUN/videos" ]; then
  ( cd "$RUN" && nohup nice -n 19 bash -c "python3 $TOOLS/render_run.py '$RUN' > render.log 2>&1; \
      python3 $TOOLS/render_views.py '$RUN' > videos.log 2>&1" >/dev/null 2>&1 & )
  echo "making videos of $RUN in the background (~2x the driving time):"
  echo "  $RUN/videos/  (1_camera 2_drivable 3_map_goal 4_planning 5_combined .mp4)   progress: tail -f $RUN/videos.log"
fi
