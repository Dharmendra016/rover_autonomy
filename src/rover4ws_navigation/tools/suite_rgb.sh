#!/bin/bash
# Full regression suite for the RGB-only stack (planner:=mppi by default; pass planner:=arcs to compare).
#   ./suite_rgb.sh [extra launch args]       -> results in /tmp/suite_rgb.log
cd "$(dirname "$0")"
L="rover4ws_rgb_navigation rgb_prototype.launch.py gui:=false rviz:=false $*"
N="python3 nav_test.py --action safe_navigate_to_pose"
F="====|result|time |final|revol|COLLISION|CONTACT|gravel"
{
echo "######## stone_yard: 3 crossings + goal beside rock_3"
./run_scenario.sh "$L" "for g in '14 0' '0.5 0' '14 0' '8.58 0.40'; do set -- \$g; $N --world stone_yard --x \$1 --y \$2 --timeout 150; done" 45 2>&1 | grep -E "$F|rock"
cp /tmp/launch.log /tmp/launch_stone.log
echo "######## test_yard: 3 goals + awkward goals"
./run_scenario.sh "$L world:=test_yard" "for g in '12 0' '1.0 2.5' '9.5 -2.5' '3.0 0.55' '-1.5 0.8' '1.2 1.8'; do set -- \$g; $N --x \$1 --y \$2 --timeout 150; done" 45 2>&1 | grep -E "$F|crate|wall |person"
cp /tmp/launch.log /tmp/launch_yard.log
echo "######## safety"
./run_scenario.sh "$L world:=test_yard x:=-8.0 y:=-10.0" "python3 safety_test.py --kill rgb_perception_node.py" 45 2>&1 | grep PHASE
echo "######## SUITE DONE"
} > /tmp/suite_rgb.log 2>&1
