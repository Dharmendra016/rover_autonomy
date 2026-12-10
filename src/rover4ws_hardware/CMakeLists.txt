cmake_minimum_required(VERSION 3.8)
project(rover4ws_hardware)

find_package(ament_cmake REQUIRED)

install(PROGRAMS scripts/esp32_bridge.py scripts/camera_node.py scripts/pvc_sim.py scripts/skid_drive.py
  DESTINATION lib/${PROJECT_NAME})
install(DIRECTORY config
  DESTINATION share/${PROJECT_NAME})

# Files edited from Windows (\wsl.localhost) lose the executable bit; restore it on every build.
file(GLOB _scripts ${CMAKE_CURRENT_SOURCE_DIR}/scripts/*.py)
add_custom_target(${PROJECT_NAME}_chmod_scripts ALL COMMAND chmod +x ${_scripts})

ament_package()
