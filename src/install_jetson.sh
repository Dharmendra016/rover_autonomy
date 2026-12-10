#!/bin/bash
# Install everything the RGB-only rover stack needs on a Jetson (JetPack 6, Ubuntu 22.04, arm64).
# No Gazebo, no desktop tools. Safe to re-run.
#
#   cd ~/Downloads/rover4ws_ws && bash src/install_jetson.sh 2>&1 | tee install.log
#
# Steps: ROS 2 Humble (ros-base) -> package dependencies via rosdep -> PyTorch for JetPack 6
#        (NVIDIA Jetson build, CUDA 12.6) -> transformers / ultralytics -> colcon build
set -e
WS="$(cd "$(dirname "$0")/.." && pwd)"
step() { echo; echo "================ $* ================"; }

step "1/6 ROS 2 apt repository"
sudo apt-get update -q
sudo apt-get install -y -q software-properties-common curl gnupg lsb-release
sudo add-apt-repository -y universe
if [ ! -f /etc/apt/sources.list.d/ros2.list ]; then
  sudo curl -sSL https://raw.githubusercontent.com/ros/rosdistro/master/ros.key \
       -o /usr/share/keyrings/ros-archive-keyring.gpg
  echo "deb [arch=$(dpkg --print-architecture) signed-by=/usr/share/keyrings/ros-archive-keyring.gpg] http://packages.ros.org/ros2/ubuntu $(. /etc/os-release && echo "$UBUNTU_CODENAME") main" \
    | sudo tee /etc/apt/sources.list.d/ros2.list > /dev/null
fi
sudo apt-get update -q

step "2/6 ROS 2 Humble base + build tools"
sudo apt-get install -y -q ros-humble-ros-base python3-colcon-common-extensions python3-rosdep python3-pip

step "3/6 package dependencies (rosdep, without simulator / GUI)"
source /opt/ros/humble/setup.bash
[ -f /etc/ros/rosdep/sources.list.d/20-default.list ] || sudo rosdep init
rosdep update --rosdistro humble
cd "$WS"
rosdep install --from-paths src --ignore-src -y --rosdistro humble \
  --skip-keys "gazebo_ros gazebo_plugins gazebo_ros2_control rover4ws_perception rviz2 rqt_image_view joint_state_publisher_gui"

step "4/6 PyTorch for JetPack 6 (NVIDIA Jetson build, CUDA 12.6)"
python3 -m pip install --user -q "numpy<2"
if ! python3 -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" 2>/dev/null; then
  ok=0
  # Pinned: torch >= 2.9 from this index needs libcudss.so.0 (cuDSS 0.x), which JetPack 6.2 does
  # not ship and the pip cuDSS wheel (libcudss.so.1) does not satisfy. 2.8.0 works on Orin.
  for idx in https://pypi.jetson-ai-lab.io/jp6/cu126 https://pypi.jetson-ai-lab.dev/jp6/cu126; do
    echo "trying $idx"
    if python3 -m pip install --user "torch==2.8.0" "torchvision==0.23.0" --index-url "$idx"; then ok=1; break; fi
  done
  [ $ok = 1 ] || { echo "ERROR: could not install the Jetson PyTorch wheel"; exit 1; }
fi
python3 -m pip install --user -q "numpy<2"     # torch may have pulled numpy 2

step "5/6 Python packages (transformers = SegFormer, ultralytics = YOLO)"
python3 -m pip install --user -q "numpy<2" "setuptools<80" "transformers>=4.45,<4.50" \
  "huggingface_hub<0.30" ultralytics
python3 - <<'PY'
import numpy, torch, transformers, ultralytics
print('numpy', numpy.__version__, '| torch', torch.__version__, '| CUDA', torch.cuda.is_available(),
      '| transformers', transformers.__version__, '| ultralytics', ultralytics.__version__)
PY

step "6/6 build the workspace"
cd "$WS" && colcon build --symlink-install
echo
echo "DONE. In every new terminal:  source /opt/ros/humble/setup.bash && source $WS/install/setup.bash"
echo "Run:   ros2 launch rover4ws_rgb_navigation rgb_real.launch.py video_device:=/dev/video0"
