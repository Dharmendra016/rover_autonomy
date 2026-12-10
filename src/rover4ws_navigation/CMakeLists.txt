cmake_minimum_required(VERSION 3.8)
project(rover4ws_navigation)

find_package(ament_cmake REQUIRED)

install(DIRECTORY config launch behavior_trees rviz
  DESTINATION share/${PROJECT_NAME})

install(PROGRAMS scripts/safety_gate.py scripts/freespace_node.py scripts/local_map_node.py scripts/speed_governor.py scripts/run_recorder.py scripts/pvc_navigator.py scripts/lifecycle_guard.py tools/render_run.py tools/render_views.py tools/stop_rover.sh
  DESTINATION lib/${PROJECT_NAME})

# Files edited from Windows (\wsl.localhost) lose the executable bit; restore it on every build.
file(GLOB _scripts ${CMAKE_CURRENT_SOURCE_DIR}/scripts/*.py ${CMAKE_CURRENT_SOURCE_DIR}/tools/*.py
                    ${CMAKE_CURRENT_SOURCE_DIR}/tools/*.sh)
add_custom_target(${PROJECT_NAME}_chmod_scripts ALL COMMAND chmod +x ${_scripts})

ament_package()
