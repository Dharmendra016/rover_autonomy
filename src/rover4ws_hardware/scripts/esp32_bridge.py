#!/usr/bin/env python3
"""
ROS 2 bridge to the rover's ESP32 motor controller (~/aisense/rover/esp32/bt_rc_car/bt_rc_car.ino).

Protocol (unchanged firmware): "M<left>,<right>\\n", each side -255..255 PWM, positive = forward.
The firmware stops the motors when commands stop for 500 ms.

  /cmd_vel (geometry_msgs/Twist: linear.x m/s, angular.z rad/s)
     -> skid-steer mix -> per-side speed (m/s) -> PWM with dead-band compensation
     -> "M<l>,<r>" over Wi-Fi (10.42.0.51:5000 on the Jetson's RoverCam hotspot),
        Bluetooth ("Rover", paired once) or USB serial.

Safety
  * commands are re-sent at 10 Hz only while /cmd_vel is fresher than `cmd_timeout`;
    after that "M0,0" is sent (and the firmware's own 500 ms timeout is a second layer)
  * /rover/estop (std_msgs/Bool) true -> stop and ignore /cmd_vel until false
  * "M0,0" on shutdown
  * link:=none -> dry run: nothing is sent, everything else (incl. /cmd_odom) works

Publishes
  /cmd_odom          nav_msgs/Odometry - the velocity the commanded PWM should produce. There are
                     no wheel encoders, so this is open-loop with a large covariance; the EKF
                     fuses it with the camera's visual odometry.
  /rover/drive_pwm   std_msgs/Int32MultiArray [left, right] actually sent
  /rover/link        std_msgs/String  link status ("wifi:10.42.0.51:5000", "dry-run", "disconnected", ...)
  /imu/data_raw      sensor_msgs/Imu  MPU6050/6500 on the ESP32 (gyro + accel, no orientation), 50 Hz,
                     in base_footprint (x forward, y left, z up), levelled (see below).
  /imu/data          the same plus roll/pitch from a complementary filter (yaw = integrated gyro,
                     relative, huge covariance). The EKF fuses its yaw RATE; safety_gate its tilt.

IMU pipeline: the bridge sends 'Y' after connecting; the firmware then streams
"I,<ms>,ax,ay,az,gx,gy,gz,tempC" on that link (chip axes, m/s^2, rad/s; the firmware removes the
gyro bias at power-on and again whenever the rover stands still). Older firmware ignores 'Y': no IMU.
  1. `imu_axes` permutes chip axes to roughly base axes (must be right-handed), e.g. "y,-x,z" when
     chip +Y points forward and the chip lies flat, face up.
  2. Levelling: the chip is mounted tilted (it was ~18 deg on the PVC rover's first mount), so the bridge averages
     gravity for 1 s while the motors are idle and rotates the data so gravity is exactly +z.
     After that the gyro z is the true yaw rate whatever the tilt (cos(17 deg) = 4 % error
     otherwise). Nothing is published on /imu/* until levelled. `imu_gravity` (chip axes) skips
     the measurement. Yaw rate needs only "up"; the forward axis matters only for roll vs pitch.

Link code follows RoverLink / _WiFiSocket / _BTSocket in ~/aisense/rover/pi3/follow_rover.py.
Only one program may hold the ESP32 link: stop rover-teleop / rover-follow / rover-remote-control first.
"""
import glob
import math
import os
import re
import socket
import struct
import subprocess
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))

import numpy as np
import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from sensor_msgs.msg import Imu
from std_msgs.msg import Bool, Float32MultiArray, Int32MultiArray, String

from skid_drive import DriveMixer  # noqa: E402

MAC_RE = re.compile(r'^[0-9A-Fa-f]{2}(:[0-9A-Fa-f]{2}){5}$')
WIFI_RE = re.compile(r'^\d{1,3}(\.\d{1,3}){3}:\d+$')
ESP32_WIFI_ADDR = ('10.42.0.51', 5000)


# ----------------------------------------------------------------------------- links
class WiFiLink:
    def __init__(self, addr, timeout=3.0):
        self.sock = socket.create_connection(addr, timeout=timeout)
        self.sock.settimeout(1.0)
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.name = f'wifi:{addr[0]}:{addr[1]}'

    def write(self, data):
        self.sock.sendall(data)

    def read(self):
        try:
            data = self.sock.recv(1024)
        except socket.timeout:
            return b''
        if not data:
            raise OSError('connection closed by ESP32')
        return data

    def close(self):
        self.sock.close()


class BluetoothLink:
    """RFCOMM via ctypes (the Jetson's Python may lack AF_BLUETOOTH support), as in follow_rover.py."""
    AF_BLUETOOTH, BTPROTO_RFCOMM = 31, 3

    def __init__(self, mac, channel=1):
        import ctypes
        libc = ctypes.CDLL('libc.so.6', use_errno=True)
        self.sock = socket.socket(self.AF_BLUETOOTH, socket.SOCK_STREAM, self.BTPROTO_RFCOMM)
        addr = bytes(int(b, 16) for b in reversed(mac.split(':')))
        sockaddr = struct.pack('=H6sBx', self.AF_BLUETOOTH, addr, channel)
        if libc.connect(self.sock.fileno(), ctypes.create_string_buffer(sockaddr, len(sockaddr)),
                        len(sockaddr)) != 0:
            err = ctypes.get_errno()
            self.sock.close()
            raise OSError(err, os.strerror(err))
        self.sock.settimeout(1.0)
        self.name = f'bt:{mac}'

    def write(self, data):
        self.sock.sendall(data)

    def read(self):
        try:
            data = self.sock.recv(1024)
        except socket.timeout:
            return b''
        if not data:
            raise OSError('connection closed by ESP32')
        return data

    def close(self):
        self.sock.close()


class SerialLink:
    def __init__(self, port):
        import serial  # pyserial
        self.ser = serial.Serial()
        self.ser.port, self.ser.baudrate, self.ser.timeout, self.ser.write_timeout = port, 115200, 0.1, 0.1
        self.ser.dtr = self.ser.rts = False          # don't reset the ESP32
        self.ser.open()
        time.sleep(2.0)
        self.ser.reset_input_buffer()
        self.ser.write(b'M0,0\n')                   # firmware answers "DRIVE TIMEOUT" 0.5 s later
        seen, deadline = b'', time.time() + 1.5
        while time.time() < deadline and b'DRIVE TIMEOUT' not in seen:
            seen += self.ser.read(256)
        if b'DRIVE TIMEOUT' not in seen:
            self.ser.close()
            raise OSError(f'{port} does not answer like the rover firmware')
        self.name = f'serial:{port}'

    def write(self, data):
        self.ser.write(data)

    def read(self):
        import serial
        try:
            return self.ser.read(256)
        except serial.SerialException as e:
            raise OSError(str(e))

    def close(self):
        self.ser.close()


def paired_mac(name='Rover'):
    try:
        out = subprocess.run(['bluetoothctl', 'devices'], capture_output=True, text=True,
                             timeout=5).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    for line in out.splitlines():
        parts = line.split(maxsplit=2)
        if len(parts) == 3 and parts[2] == name:
            return parts[1]
    return None


def open_link(spec):
    """spec: auto | wifi | IP:port | bt | MAC | /dev/ttyUSB0 ... (same choices as follow_rover.py --port)."""
    errors = []
    if spec in ('auto', 'wifi') or WIFI_RE.match(spec):
        addr = ESP32_WIFI_ADDR
        if WIFI_RE.match(spec):
            host, _, port = spec.partition(':')
            addr = (host, int(port))
        try:
            return WiFiLink(addr)
        except OSError as e:
            errors.append(f'wifi {addr[0]}:{addr[1]}: {e}')
    if spec in ('auto', 'bt') or MAC_RE.match(spec):
        mac = spec if MAC_RE.match(spec) else paired_mac()
        if mac:
            try:
                return BluetoothLink(mac)
            except OSError as e:
                errors.append(f'bt {mac}: {e}')
        else:
            errors.append('bt: no paired device named "Rover"')
    ports = sorted(glob.glob('/dev/ttyUSB*') + glob.glob('/dev/ttyACM*')) if spec == 'auto' else \
        ([spec] if spec.startswith('/dev/') else [])
    for p in ports:
        try:
            return SerialLink(p)
        except (OSError, ImportError) as e:
            errors.append(f'serial {p}: {e}')
    raise OSError('; '.join(errors) or f'no link for {spec!r}')


# ----------------------------------------------------------------------------- node
class Esp32Bridge(Node):

    def __init__(self):
        super().__init__('esp32_bridge')
        p = self.declare_parameter
        p('link', 'auto')                # auto | wifi | IP:port | bt | MAC | /dev/ttyUSB0 | none
        # Calibrated on the stone lane 2026-11-19 (tools/selfcal_record.py + tape):
        #   straight: PWM 130 -> 0.14 m/s, PWM 170 -> 0.28 m/s  =>  PWM = 90 + 285 * v
        #   in place: PWM +-170 for 1 s -> 13-14 deg (camera)    =>  yaw ~29 % of geometry,
        #   effective track 0.58 m / 0.29 = 2.0 m; below ~PWM 160 it may not break free at all
        p('effective_track', 1.0)        # m, only used when yaw_control:=false (old open-loop mix)
        # 2026-12-04: mix with the measured skid-steer yaw model + gyro closed loop (skid_drive.py).
        # The old mix (v -+ w*track/2) gave 10-30 % of the commanded yaw rate in arcs and the same
        # +-165 PWM for every spot turn (real runs 2026-12-03).
        p('yaw_control', True)
        p('yaw_gain', 0.39)              # rad/s per m/s side-speed difference (measured)
        p('yaw_deadband', 0.065)         # m/s side difference lost to scrub (measured)
        p('yaw_kp', 0.6)                 # gyro loop: proportional on the yaw-rate error
        p('yaw_ki', 1.2)                 # gyro loop: integral (surface / battery changes)
        p('yaw_i_max', 0.35)             # rad/s, integral clamp
        p('min_pwm', 90)                 # PWM where the wheels start turning when driving straight
        p('pwm_per_mps', 285.0)          # PWM per m/s above min_pwm (calibrated)
        p('turn_min_pwm', 165)           # opposite-direction sides (turning in place) need this to break free
        p('move_min_pwm', 115)           # any side that should move gets at least this (stone: 90 sticks)
        p('kick_pwm', 150)               # starting from standstill: this much for kick_time, then normal
        p('kick_time', 0.25)
        p('max_pwm', 255)                # hard cap per side (of 255). Full thrust since 2026-12-04: the
        #                                  firmware ramps PWM (soft start, no instant reversals)
        p('spin_max_pwm', 230)           # spot turns: 255 gave 3 BROWNOUT resets (2026-12-04); -10 per reset
        p('yaw_kp_drive', 0.25)          # gyro loop while driving (low: it only trims the heading)
        p('yaw_ki_drive', 0.3)
        p('gyro_tau', 0.1)               # s, low-pass on the gyro for the yaw loop (motor vibration)
        p('min_speed', 0.04)             # m/s per side below which that side is not driven
        p('max_speed', 0.35)             # m/s, clamp on |linear.x|
        p('max_yaw_rate', 0.6)           # rad/s, clamp on |angular.z|
        p('cmd_timeout', 0.5)            # s without /cmd_vel -> stop
        p('rate', 20.0)                  # Hz re-send + yaw loop (firmware times out after 500 ms)
        p('imu', True)                   # ask the ESP32 for its MPU6050 stream
        # base x,y,z = these chip axes (sign allowed). PVC rover, re-mounted 2026-12-02 (user):
        # chip Y = forward/back, X = left/right, Z up -> "y,-x,z" if the +Y arrow points to the
        # front (base y = left = -chip X). If ~/rover.sh imucheck says forward is -y: "-y,x,z".
        # The levelling corrects any tilt and even an upside-down chip; the yaw rate is right either way.
        p('imu_axes', 'y,-x,z')
        p('imu_level', True)             # rotate so measured gravity is exactly +z (see docstring)
        p('imu_gravity', [0.0])          # chip-axis gravity to level with; [0.0] = measure at start
        p('imu_frame', 'base_footprint')
        p('imu_gyro_var', 1e-4)          # (0.01 rad/s)^2: noise is 0.001, the rest is bias drift
        p('imu_tilt_tau', 1.0)           # s, complementary filter: trust accel over this time
        gp = lambda n: self.get_parameter(n).value  # noqa: E731
        self.spec = str(gp('link'))
        self.track = gp('effective_track')
        self.min_pwm, self.k_pwm, self.max_pwm = gp('min_pwm'), gp('pwm_per_mps'), gp('max_pwm')
        self.turn_min_pwm = gp('turn_min_pwm')
        self.move_min_pwm, self.kick_pwm, self.kick_time = gp('move_min_pwm'), gp('kick_pwm'), gp('kick_time')
        self.moving_since = [None, None]                             # per side: when it started moving
        self.min_speed = gp('min_speed')
        self.yaw_control = bool(gp('yaw_control'))
        self.mixer = DriveMixer(min_pwm=self.min_pwm, pwm_per_mps=self.k_pwm, max_pwm=self.max_pwm,
                                move_min_pwm=self.move_min_pwm, turn_min_pwm=self.turn_min_pwm,
                                yaw_gain=gp('yaw_gain'), yaw_deadband=gp('yaw_deadband'),
                                kp=gp('yaw_kp'), ki=gp('yaw_ki'), i_max=gp('yaw_i_max'),
                                kp_drive=gp('yaw_kp_drive'), ki_drive=gp('yaw_ki_drive'),
                                spin_max_pwm=gp('spin_max_pwm'))
        self.gyro_tau = float(gp('gyro_tau'))
        self.gyro_f = None                                           # low-passed yaw rate
        self.esp_resets = 0
        self.gyro_z, self.gyro_t = None, 0.0                         # latest levelled yaw rate
        self.tick_t = None
        self.max_v, self.max_w = gp('max_speed'), gp('max_yaw_rate')
        self.timeout = gp('cmd_timeout')
        self.imu_on, self.imu_frame = bool(gp('imu')), str(gp('imu_frame'))
        self.imu_P = self.parse_axes(str(gp('imu_axes')))               # chip -> rough base
        self.imu_M = None                                                # chip -> levelled base
        self.imu_level_on = bool(gp('imu_level'))
        self.imu_gyro_var, self.imu_tau = float(gp('imu_gyro_var')), float(gp('imu_tilt_tau'))
        self.imu_buf = []                                                # accel while levelling
        self.imu_wait_t = None
        g0 = [float(x) for x in gp('imu_gravity')]
        if not self.imu_level_on:
            self.imu_M = self.imu_P
        elif len(g0) == 3:
            self.imu_M = self.level_matrix(self.imu_P @ np.array(g0)) @ self.imu_P
            self.log_level(np.array(g0), 'from imu_gravity')
        self.rpy, self.imu_t = [0.0, 0.0, 0.0], None                     # complementary filter
        self.imu_n, self.imu_warned = 0, False
        # 2026-12-09: time of the last line from the ESP32 (IMU at 50 Hz = its heartbeat). A power-bank
        # cut-out left the TCP link 'up' for 34 s while the ESP32 was dead; the bridge kept reporting
        # the motion its PWM should produce, the EKF 'turned' 25 deg the rover never did, and the map smeared
        self.t_rx, self.silent = time.time(), False

        self.link = None
        self.lock = threading.Lock()
        self.cmd = Twist()
        self.cmd_t = 0.0
        self.estop = False
        self.last_sent = None
        self.status = None

        self.create_subscription(Twist, 'cmd_vel', self.on_cmd, 10)
        self.create_subscription(Bool, '/rover/estop', self.on_estop, 10)
        self.pub_odom = self.create_publisher(Odometry, '/cmd_odom', 10)
        self.pub_pwm = self.create_publisher(Int32MultiArray, '/rover/drive_pwm', 10)
        self.pub_link = self.create_publisher(String, '/rover/link', 10)
        self.pub_imu_raw = self.create_publisher(Imu, '/imu/data_raw', 50)
        self.pub_imu = self.create_publisher(Imu, '/imu/data', 50)
        # [v_cmd, w_cmd, gyro_w, w_ff (after the loop), pwm_l, pwm_r, closed_loop 0/1]
        self.pub_drive = self.create_publisher(Float32MultiArray, '/rover/drive_state', 10)
        if self.spec != 'none':
            threading.Thread(target=self.connect_loop, daemon=True).start()
        else:
            self.set_status('dry-run')
        self.create_timer(1.0 / gp('rate'), self.tick)
        self.get_logger().info(f'esp32_bridge: link={self.spec}, min_pwm={self.min_pwm}, '
                               f'max_pwm={self.max_pwm}, pwm_per_mps={self.k_pwm}')

    def set_status(self, s):
        if s != self.status:
            self.status = s
            try:
                self.pub_link.publish(String(data=s))
            except Exception:                                    # ROS shutting down
                pass
            self.get_logger().info(f'link: {s}')

    def connect_loop(self):
        warned = False
        while rclpy.ok():
            if self.link is None:
                try:
                    link = open_link(self.spec)
                    with self.lock:
                        self.link = link
                    self.t_rx, self.silent = time.time(), False
                    self.set_status(link.name)
                    warned = False
                except OSError as e:
                    if not warned:
                        self.get_logger().warn(f'ESP32 not reachable ({e}) - retrying every 3 s, '
                                               'motors not driven')
                        warned = True
                    self.set_status('disconnected')
            if self.link is not None:
                self.read_loop(self.link)            # returns when the link drops
            time.sleep(1.0)

    def read_loop(self, link):
        """Read the ESP32's output on this link (IMU lines; everything else is ignored)."""
        buf, t_on = b'', time.time()
        if self.imu_on:
            try:
                link.write(b'Y')                     # no newline: the firmware ignores it anyway
            except OSError:
                pass
        while rclpy.ok() and self.link is link:
            try:
                data = link.read()
            except (OSError, ValueError, TypeError, AttributeError) as e:   # closed by send() on another thread, or dropped
                if self.link is link:
                    self.drop(link, e)
                return
            buf += data
            if data:
                self.t_rx = time.time()
            while b'\n' in buf:
                line, buf = buf.split(b'\n', 1)
                if line.startswith(b'I,'):
                    self.on_imu_line(line.decode(errors='replace').strip())
                elif line.startswith(b'R,'):
                    self.on_reset_line(line.decode(errors='replace').strip())
            if len(buf) > 4096:
                buf = b''
            if self.imu_on and not self.imu_warned and self.imu_n == 0 and time.time() - t_on > 3.0:
                self.imu_warned = True
                self.get_logger().warn('no IMU data from the ESP32 (firmware without MPU6050 support?) '
                                       '- /imu/data_raw not published')

    @staticmethod
    def parse_axes(spec):
        """'-y,x,z' -> 3x3 matrix P with base = P @ chip. Must be a rotation (right-handed):
        a mirrored mapping would flip the sign of the yaw rate."""
        P = np.zeros((3, 3))
        toks = spec.replace(' ', '').lower().split(',')
        if len(toks) != 3:
            raise ValueError(f'imu_axes must name x, y and z once each, got {spec!r}')
        for row, tok in enumerate(toks):
            P[row, 'xyz'.index(tok.lstrip('+-'))] = -1.0 if tok.startswith('-') else 1.0
        if sorted(np.flatnonzero(P) % 3) != [0, 1, 2]:
            raise ValueError(f'imu_axes must name x, y and z once each, got {spec!r}')
        if np.linalg.det(P) < 0:
            raise ValueError(f'imu_axes {spec!r} is a mirror image (left-handed): flip the sign of one axis')
        return P

    @staticmethod
    def level_matrix(g):
        """Smallest rotation R with R @ g/|g| = +z (Rodrigues)."""
        u = g / np.linalg.norm(g)
        v = np.cross(u, [0.0, 0.0, 1.0])
        s, c = np.linalg.norm(v), u[2]
        if s < 1e-9:
            return np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])
        K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
        return np.eye(3) + K + K @ K * ((1 - c) / s ** 2)

    def log_level(self, g_chip, how):
        g_rough = self.imu_P @ g_chip
        tilt = math.degrees(math.acos(max(-1.0, min(1.0, g_rough[2] / np.linalg.norm(g_rough)))))
        self.get_logger().info(
            f'IMU levelled {how}: gravity (chip) {g_chip[0]:+.2f} {g_chip[1]:+.2f} {g_chip[2]:+.2f} m/s^2 '
            f'(|g| {np.linalg.norm(g_chip):.2f}), mount tilt {tilt:.1f} deg from imu_axes up. '
            f'To skip this next time: -p imu_gravity:="[{g_chip[0]:.2f},{g_chip[1]:.2f},{g_chip[2]:.2f}]"')

    def try_level(self, acc_chip):
        """Collect gravity while the motors are idle; True once imu_M is set."""
        now = time.time()
        if self.imu_wait_t is None:
            self.imu_wait_t = now
        idle = self.last_sent in (None, (0, 0))                       # motors off (accel std checks the rest)
        if not idle:
            self.imu_buf = []
            return False
        self.imu_buf.append(acc_chip)
        if len(self.imu_buf) < 50:                                       # 1 s at 50 Hz
            return False
        a = np.array(self.imu_buf)
        self.imu_buf = []
        g = a.mean(0)
        if a.std(0).max() > 0.25 or not 8.0 < np.linalg.norm(g) < 11.5:  # moving / being handled
            if now - self.imu_wait_t > 10.0:
                self.imu_wait_t = now
                self.get_logger().warn('IMU: cannot level - the rover is not standing still '
                                       f'(accel std {a.std(0).max():.2f} m/s^2); /imu/* not published yet')
            return False
        R = self.level_matrix(self.imu_P @ g)
        self.imu_M = R @ self.imu_P
        self.log_level(g, 'from 1 s of gravity')
        return True

    def on_reset_line(self, line):
        """Firmware (2026-12-04) says why it last started: R,<reason>,<boot count>."""
        parts = line.split(',')
        reason = parts[1] if len(parts) > 1 else '?'
        boots = parts[2] if len(parts) > 2 else '?'
        if reason in ('POWERON', 'SW', 'OTA'):
            self.get_logger().info(f'ESP32 started: {reason} (boot {boots})')
            return
        self.esp_resets += 1
        msg = f'ESP32 RESET: {reason} (boot {boots}, {self.esp_resets} this session)'
        m = self.mixer
        m.spin_max_pwm = max(200, m.spin_max_pwm - 10)
        if reason == 'BROWNOUT':
            msg += ' - its supply sagged under motor load (fix: separate 5 V supply / big capacitor)'
        else:
            msg += (' - the ESP32 program crashed under motor load (2026-12-04: PANIC / INT_WDT / WDT '
                    'only with the wheels on the ground: motor noise on its supply or the I2C wires)')
        msg += f'. Spot-turn power lowered to PWM {m.spin_max_pwm}'
        self.get_logger().error(msg)

    def on_imu_line(self, line):
        parts = line.split(',')
        if parts[1] == 'ERR':
            if not self.imu_warned:
                self.imu_warned = True
                self.get_logger().error('ESP32 reports the MPU6050 is not responding (check wiring: '
                                        'VCC 3V3, GND, SDA GPIO21, SCL GPIO22)')
            return
        try:
            v = [float(x) for x in parts[2:9]]
        except ValueError:
            return
        if len(v) != 7:
            return
        acc_chip, gyr_chip = np.array(v[0:3]), np.array(v[3:6])
        if self.imu_n == 0 or self.imu_warned:
            self.imu_warned = False
            self.get_logger().info(f'IMU streaming ({line.split(",")[-1]} C)'
                                   + ('' if self.imu_M is not None else ' - levelling (keep the rover still)'))
        self.imu_n += 1
        if self.imu_M is None and not self.try_level(acc_chip):
            return
        acc, gyr = self.imu_M @ acc_chip, self.imu_M @ gyr_chip
        stamp = self.get_clock().now()
        t_new = time.time()
        g = float(gyr[2])
        if self.gyro_f is None or t_new - self.gyro_t > 0.2:
            self.gyro_f = g
        else:
            dtg = t_new - self.gyro_t
            self.gyro_f += dtg / (self.gyro_tau + dtg) * (g - self.gyro_f)
        self.gyro_z, self.gyro_t = g, t_new

        # complementary filter: roll/pitch from gyro, pulled toward the accel's gravity direction
        t = stamp.nanoseconds * 1e-9
        first = self.imu_t is None
        dt = 0.0 if first else min(max(t - self.imu_t, 0.0), 0.1)
        self.imu_t = t
        r, p, y = self.rpy
        r, p, y = r + gyr[0] * dt, p + gyr[1] * dt, y + gyr[2] * dt     # small-angle (rover ~level)
        if first:
            dt = 1e9                                                     # first sample: take the accel tilt
        if abs(np.linalg.norm(acc) - 9.81) < 1.5:                        # not in a bump / crash
            a = dt / (self.imu_tau + dt)
            r += a * (math.atan2(acc[1], acc[2]) - r)
            p += a * (math.atan2(-acc[0], math.hypot(acc[1], acc[2])) - p)
        self.rpy = [r, p, math.atan2(math.sin(y), math.cos(y))]

        m = Imu()
        m.header.stamp = stamp.to_msg()
        m.header.frame_id = self.imu_frame
        m.linear_acceleration.x, m.linear_acceleration.y, m.linear_acceleration.z = acc.tolist()
        m.angular_velocity.x, m.angular_velocity.y, m.angular_velocity.z = gyr.tolist()
        gv = self.imu_gyro_var
        m.angular_velocity_covariance = [gv, 0.0, 0.0, 0.0, gv, 0.0, 0.0, 0.0, gv]
        m.linear_acceleration_covariance = [0.04, 0.0, 0.0, 0.0, 0.04, 0.0, 0.0, 0.0, 0.04]  # (0.2 m/s^2)^2
        m.orientation_covariance[0] = -1.0                       # data_raw: no orientation
        try:
            self.pub_imu_raw.publish(m)
            cr, sr, cp, sp = math.cos(r / 2), math.sin(r / 2), math.cos(p / 2), math.sin(p / 2)
            cy, sy = math.cos(self.rpy[2] / 2), math.sin(self.rpy[2] / 2)
            m.orientation.w = cr * cp * cy + sr * sp * sy
            m.orientation.x = sr * cp * cy - cr * sp * sy
            m.orientation.y = cr * sp * cy + sr * cp * sy
            m.orientation.z = cr * cp * sy - sr * sp * cy
            m.orientation_covariance = [0.003, 0.0, 0.0, 0.0, 0.003, 0.0, 0.0, 0.0, 1e3]   # yaw: relative only
            self.pub_imu.publish(m)
        except Exception:                                        # ROS shutting down
            return

    def drop(self, link, err):
        self.get_logger().warn(f'{link.name} dropped ({err}) - reconnecting')
        with self.lock:
            try:
                link.close()
            except OSError:
                pass
            if self.link is link:
                self.link = None
        self.set_status('disconnected')

    def on_cmd(self, msg):
        with self.lock:
            self.cmd, self.cmd_t = msg, time.time()

    def on_estop(self, msg):
        self.estop = bool(msg.data)
        self.get_logger().warn('E-STOP ' + ('ON - motors stopped' if self.estop else 'released'))
        if self.estop:
            self.send(0, 0)

    def mix(self, v, w):
        """
        Body velocity -> (left, right) PWM.
        * per-side speed of a skid-steer body: v -/+ w * effective_track / 2
        * both sides are scaled down together if either would exceed max_pwm, so the
          curvature (the turn) is kept rather than distorted by one side saturating
        * dead-band compensation: |speed| >= min_speed maps to min_pwm + pwm_per_mps * |speed|;
          smaller speeds are 0 - otherwise a tiny correction (e.g. -0.02 m/s) became PWM -94
          and drove that side backwards
        """
        sl, sr = v - w * self.track / 2, v + w * self.track / 2
        top = (self.max_pwm - self.min_pwm) / self.k_pwm            # fastest side speed, m/s
        peak = max(abs(sl), abs(sr))
        if peak > top:
            sl, sr = sl * top / peak, sr * top / peak

        spinning = sl * sr < 0                                       # sides in opposite directions

        def pwm(s):
            if abs(s) < self.min_speed:
                return 0
            mag = max(self.min_pwm + self.k_pwm * abs(s), self.move_min_pwm)
            if spinning:
                mag = max(mag, self.turn_min_pwm)                    # break static friction
            return int(math.copysign(min(mag, self.max_pwm), s))
        return pwm(sl), pwm(sr)

    def kick(self, pwm, side):
        """Break static friction: the first kick_time s after a side starts moving it gets kick_pwm."""
        now = time.time()
        if pwm == 0:
            self.moving_since[side] = None
            return 0
        if self.moving_since[side] is None:
            self.moving_since[side] = now
        if now - self.moving_since[side] < self.kick_time:
            return int(math.copysign(max(abs(pwm), self.kick_pwm), pwm))
        return pwm

    def pwm_to_speed(self, pwm):
        if pwm == 0:
            return 0.0
        return math.copysign(max(abs(pwm) - self.min_pwm, 0) / self.k_pwm, pwm)

    def tick(self):
        with self.lock:
            cmd, age = self.cmd, time.time() - self.cmd_t
        if self.estop or age > self.timeout:
            v = w = 0.0
        else:
            v = max(-self.max_v, min(self.max_v, cmd.linear.x))
            w = max(-self.max_w, min(self.max_w, cmd.angular.z))
        now = time.time()
        dt = 0.05 if self.tick_t is None else min(max(now - self.tick_t, 0.0), 0.2)
        self.tick_t = now
        if self.yaw_control:
            gyro_age = None if self.gyro_z is None else now - self.gyro_t
            left, right = self.mixer.mix(v, w, self.gyro_f, gyro_age, dt)
        else:
            left, right = self.mix(v, w)                  # +w = turn left: left side slower
        left, right = self.kick(left, 0), self.kick(right, 1)
        self.send(left, right)
        try:
            self.pub_drive.publish(Float32MultiArray(data=[
                float(v), float(w), float(self.gyro_z or 0.0), float(self.mixer.integral),
                float(left), float(right), float(self.mixer.closed_loop)]))
        except Exception:                                        # ROS shutting down
            pass

        # what that PWM should produce (open loop, incl. dead band and the cap). With no motor link
        # (dry run, or link down) nothing moves - report zero, or the EKF would invent motion
        # (a dry-run "spin" once made it believe it had turned 74 deg and smeared the costmap)
        if self.spec == 'none' or self.link is None:
            left = right = 0
        # ESP32 silent (IMU stream stopped): it is not driving whatever we send - report no motion,
        # tell everyone the link is down, and drop the socket after 1.5 s so it reconnects
        if self.link is not None and self.imu_on and self.imu_n > 0:
            quiet = time.time() - self.t_rx
            if quiet > 0.4:
                left = right = 0
                if not self.silent:
                    self.silent = True
                    self.get_logger().error(f'ESP32 silent for {quiet:.1f} s (power cut / crash?) - '
                                            'motion not reported, link marked down')
                    self.set_status('disconnected')
                if quiet > 1.5:
                    self.drop(self.link, 'silent > 1.5 s')
            elif self.silent:
                self.silent = False
                self.get_logger().warn('ESP32 talking again')
                self.set_status(self.link.name)
        if self.yaw_control:
            # what the measured skid model says this PWM does (no stiction)
            vx, wz = self.mixer.last if (left or right) else (0.0, 0.0)
        else:
            vl, vr = self.pwm_to_speed(left), self.pwm_to_speed(right)
            vx, wz = (vl + vr) / 2, (vr - vl) / self.track
        o = Odometry()
        o.header.stamp = self.get_clock().now().to_msg()
        o.header.frame_id = 'odom'
        o.child_frame_id = 'base_footprint'
        o.twist.twist.linear.x = vx
        o.twist.twist.angular.z = wz
        c = [0.0] * 36
        # weak prior only (skid steer slips, wheels can spin in place): camera VO must dominate
        c[0], c[7], c[35] = 0.09, 0.01, 0.36      # (0.3 m/s)^2, small lateral, (0.6 rad/s)^2
        c[14] = c[21] = c[28] = 1e6
        o.twist.covariance = c
        self.pub_odom.publish(o)

    def send(self, left, right):
        try:
            self.pub_pwm.publish(Int32MultiArray(data=[left, right]))
        except Exception:    # ROS context already shut down (SIGTERM): still send the stop below
            pass
        if self.spec == 'none':
            return
        with self.lock:
            link = self.link
        if link is None:
            return
        try:
            link.write(f'M{left},{right}\n'.encode())
            self.last_sent = (left, right)
        except OSError as e:
            self.drop(link, e)

    def shutdown(self):
        for _ in range(3):
            self.send(0, 0)
            time.sleep(0.05)
        if self.link is not None:
            try:
                self.link.close()
            except OSError:
                pass


def main():
    rclpy.init()
    node = Esp32Bridge()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.shutdown()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
