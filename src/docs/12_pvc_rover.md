# 12. The aisense PVC rover (real hardware, skid steer)

The rover whose code lives in `~/aisense/rover` on jetson3 is **not** the 4-wheel-steering rover
modelled in chapters 1–11. It is a PVC-frame **skid-steer** rover:

| | |
|---|---|
| Frame | 16 × 16 in PVC top square, red deck, 4 legs at 45° |
| Wheels | 4 × 5 in off-road tyres, each with its own DC gear motor; left pair and right pair wired together |
| Size | ~25 in across the wheels, ~30 in front to rear (`side-view-dimensioned.png`, `three-quarter-view-dimensioned.png`) |
| Motor controller | ESP32 + two motor drivers (`esp32/bt_rc_car/bt_rc_car.ino`) |
| Protocol | `M<left>,<right>\n`, each −255…255 PWM; motors stop if no command for 500 ms |
| Links | Wi-Fi TCP `10.42.0.51:5000` on the Jetson's `RoverCam` hotspot · Bluetooth "Rover" · USB serial 115200 |
| Camera | USB webcam on the deck's front edge, or the CCTV over Ethernet (RTSP, 1–2 s behind) |
| Sensors | **no wheel encoders, no IMU** |
| Existing software | `pi3/follow_rover.py` (person follower), `Teleoperation_dashboar/server/teleop_server.py` (web teleop, service `rover-teleop`), `pi3/camrec.py` (recorder, service `rover-camrec`) |

## 12.1 What was added (package `rover4ws_hardware` + config)

| File | Role |
|---|---|
| `rover4ws_hardware/scripts/esp32_bridge.py` | `/cmd_vel` → skid-steer mix → PWM with dead-band compensation → `M<l>,<r>`; link code ported from `RoverLink`; 10 Hz resend, stops after 0.5 s without `/cmd_vel`, `/rover/estop`, `M0,0` on shutdown, `link:=none` dry run; publishes `/cmd_odom` (open-loop velocity), `/rover/drive_pwm`, `/rover/link` |
| `rover4ws_hardware/scripts/camera_node.py` | USB / RTSP / HTTP camera → `/camera/image_raw` + `camera_info` (approach of `pi3/camera.py`: newest frame only, never stale) |
| `rover4ws_hardware/tools/fake_esp32.py` | TCP server speaking the firmware protocol, for testing without the rover |
| `rover4ws_description/urdf/pvc_rover.urdf.xacro` | model of this rover (simulation: skid-steer drive plugin, anisotropic tyre friction) |
| `rover4ws_localization/config/ekf_skid.yaml` | EKF: `/cmd_odom` (open loop) + camera optical-flow odometry (+ IMU if one is added) |
| `rover4ws_rgb_navigation/config/rgb_skid_nav2.yaml` | MPPI **DiffDrive** model, SmacPlanner2D, PVC footprint, slow zone only |
| `rover4ws_navigation/scripts/safety_gate.py` | new `forward_stop`: obstacle ahead blocks *forward* motion only — turning and reversing still pass (like `teleop_server.py`) |
| `rover4ws_rgb_navigation/launch/pvc_rover.launch.py` | one launch for simulation (`sim:=true`) and the real rover |

### PWM mapping (`esp32_bridge.py` parameters — calibrate them)
```
side speed  = v ∓ w · effective_track/2          effective_track 0.80 m (0.58 m track × skid slip ~1.4)
PWM         = sign · (min_pwm + pwm_per_mps · |speed|)    min_pwm 90, pwm_per_mps 220, capped at max_pwm 160
|speed| < min_speed (0.04 m/s) → 0;  if a side exceeds the cap both sides are scaled together
```
Defaults come from the existing code (`follow_rover.py` min PWM 90, `teleop_server.py` 220 PWM ≈ 1 m/s).

Verified against `fake_esp32.py`: forward 0.3 m/s → `M156,156`; spin 1 rad/s → `M-160,160`; no `/cmd_vel`
→ `M0,0` after 0.5 s; e-stop blocks everything; killing the bridge sends `M0,0` immediately.

## 12.2 Running on the rover (Jetson)

```bash
# 1. free the ESP32 link and the camera (they are held by the existing services)
sudo systemctl stop rover-teleop rover-follow rover-remote-control rover-camrec

# 2. environment
source /opt/ros/humble/setup.bash && source ~/Downloads/rover4ws_ws/install/setup.bash

# 3a. DRY RUN first - perception, mapping and planning run, motors are NOT driven
ros2 launch rover4ws_rgb_navigation pvc_rover.launch.py link:=none source:=usb

# 3b. driving (wheels off the ground for the first test!)
ros2 launch rover4ws_rgb_navigation pvc_rover.launch.py link:=wifi source:=usb

# 4. goals (second terminal)
ros2 run rover4ws_rgb_navigation go_to.py --forward 2
ros2 topic pub --once /rover/estop std_msgs/Bool "{data: true}"     # software stop
```
`link:=` `auto | wifi | 10.42.0.51:5000 | bt | <MAC> | /dev/ttyUSB0 | none` ·
`source:=` `usb | /dev/videoN | rtsp://… | http://127.0.0.1:8081/` · `calibration_file:=…/ost.yaml` ·
`seg_model:=nvidia/segformer-b0-finetuned-ade-512-512` (faster on the Orin Nano).

To give the robot back to the existing software: `sudo systemctl start rover-teleop rover-camrec`.

## 12.3 First-test procedure on the real rover

1. **Dry run** (`link:=none`): check `/camera/image_raw` and `/rgb/dashboard` (perception sees the floor as
   free, obstacles as obstacles), `ros2 topic echo /rover/drive_pwm` shows sensible PWM when a goal is given.
2. **Wheels off the ground**, `link:=wifi`: `ros2 topic pub -r 10 /cmd_vel geometry_msgs/Twist "{linear: {x: 0.2}}"`
   → both sides forward; `{angular: {z: 0.8}}` → left backward, right forward. Swap/negate if not.
3. **Calibrate** on the floor: drive 0.2 m/s for 10 s, measure the distance → adjust `pwm_per_mps`;
   spin at 0.8 rad/s for 10 s, count the turns → adjust `effective_track`. Check `min_pwm` (does 90 move it?).
4. **Measure the robot**: camera lens height and tilt (most important — every distance depends on it),
   track, wheelbase → `pvc_rover.urdf.xacro`. Calibrate the webcam (`camera_calibration`).
5. Short goals (`go_to.py --forward 1.5`) in an empty area with someone at the ESP32's power switch.

## 12.4 Status (simulation, 2026-11-02)

- ESP32 bridge: all protocol/safety tests pass against the fake ESP32.
- Skid-steer simulation: the rover turns on the spot (~0.85 rad/s for 1.0 commanded) after modelling
  real tyre friction (equal friction in all directions made it impossible to turn - physically correct
  for a body longer than it is wide).
- Navigation, test_yard, 3 goals in a row: **2/3** (39 s and 133 s); the third stopped next to crate_a with
  MPPI outputting zero velocity. **Open issue:** MPPI tuning for the long (0.84 m) skid-steer body close to
  obstacles (likely inflation / CostCritic vs. turning in place). Not yet tested in stone_yard.
- Real rover: **not tested** — it was powered off / out of range (ESP32 and camera unreachable).

## 12.5 Known limitations

- No encoders and no IMU: odometry is camera optical flow + open-loop commands. It drifts more than on a
  robot with encoders; flow fails on featureless floors and in the dark. An IMU (e.g. BNO055/MPU-6050 on
  the ESP32 or the Jetson) would help a lot - `ekf_skid.yaml` already listens on `/imu/data`.
- The CCTV camera's 1–2 s lag is too much for autonomous driving; use the USB webcam.
- Skid steering on grass/gravel slips a lot - expect turns to come out wider than commanded.
