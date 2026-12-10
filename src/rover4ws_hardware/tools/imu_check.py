#!/usr/bin/env python3
"""
Look at the rover's MPU6050/6500 (gyro + accelerometer on the ESP32) before trusting it in the EKF.
No motors are driven: you move the rover BY HAND when asked.

    sudo systemctl stop rover-teleop            # only one program may hold the ESP32 link
    python3 imu_check.py                        # Wi-Fi 10.42.0.51:5000
    python3 imu_check.py --link /dev/ttyUSB0    # USB
    python3 imu_check.py --link 127.0.0.1:5000  # tools/fake_esp32.py --tilted

Steps
  1. STILL 5 s     gyro bias left after the firmware's calibration + noise per axis, gravity, tilt
  2. TURN LEFT     rotate the rover by hand ~90 deg counter-clockwise (seen from above), hold still:
                   integrated angle per chip axis and of the levelled yaw (should be ~ +90)
  3. PUSH FORWARD  push it ~0.5 m forward and stop: which chip axis is forward -> imu_axes
At the end it prints the esp32_bridge parameters to use (imu_axes, imu_gravity).
"""
import argparse
import math
import socket
import sys
import time

import numpy as np


def connect(spec):
    if spec.startswith('/dev/'):
        import serial
        s = serial.Serial(spec, 115200, timeout=0.1)
        s.dtr = s.rts = False
        time.sleep(2.0)
        s.reset_input_buffer()
        return s.write, lambda: s.read(512)
    host, _, port = spec.partition(':')
    sock = socket.create_connection((host, int(port or 5000)), timeout=3.0)
    sock.settimeout(0.1)

    def rd():
        try:
            d = sock.recv(1024)
        except socket.timeout:
            return b''
        if not d:
            raise OSError('ESP32 closed the connection')
        return d
    return sock.sendall, rd


class Stream:
    def __init__(self, spec):
        self.write, self.read = connect(spec)
        self.buf = b''
        self.write(b'Y')
        self.temp = None

    def samples(self, seconds):
        """[(t, ax, ay, az, gx, gy, gz)] for `seconds` (chip axes, m/s^2, rad/s)."""
        drop = time.time() + 0.3            # drop what queued up during the countdown
        while time.time() < drop:
            self.read()
        self.buf = b''
        out, end = [], time.time() + seconds
        while time.time() < end:
            self.buf += self.read()
            while b'\n' in self.buf:
                line, self.buf = self.buf.split(b'\n', 1)
                p = line.decode(errors='replace').strip().split(',')
                if p[0] != 'I':
                    continue
                if len(p) > 1 and p[1] == 'ERR':
                    sys.exit('ESP32 says the MPU is not responding - check wiring (SDA 21, SCL 22, 3V3, GND)')
                try:
                    v = [float(x) for x in p[1:9]]
                except ValueError:
                    continue
                if len(v) == 8:
                    self.temp = v[7]
                    out.append([v[0] / 1000.0] + v[1:7])
        return np.array(out).reshape(-1, 7)


def level_matrix(g):
    u = g / np.linalg.norm(g)
    v = np.cross(u, [0.0, 0.0, 1.0])
    s, c = np.linalg.norm(v), u[2]
    if s < 1e-9:
        return np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K * ((1 - c) / s ** 2)


def nearest_axis(vec):
    i = int(np.argmax(np.abs(vec)))
    return ('-' if vec[i] < 0 else '') + 'xyz'[i], abs(vec[i]) / np.linalg.norm(vec)


def countdown(msg, n=3):
    print(f'\n>>> {msg}')
    for i in range(n, 0, -1):
        print(f'    {i}...', flush=True)
        time.sleep(1)
    print('    GO', flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--link', default='10.42.0.51:5000')
    ap.add_argument('--still', type=float, default=5.0)
    ap.add_argument('--turn', type=float, default=10.0)
    ap.add_argument('--push', type=float, default=6.0)
    ap.add_argument('--skip-push', action='store_true')
    a = ap.parse_args()
    try:
        st = Stream(a.link)
    except OSError as e:
        sys.exit(f'cannot reach the ESP32 at {a.link}: {e}\n(is it powered? is rover-teleop / the ROS stack '
                 'holding the link? sudo systemctl stop rover-teleop; ~/rover.sh stop)')
    if not len(st.samples(2.0)):
        sys.exit('connected, but no IMU lines after sending "Y" - firmware without IMU support?')

    # ------------------------------------------------------------------ 1. still
    countdown(f'1/3 STILL: do not touch the rover for {a.still:.0f} s')
    s = st.samples(a.still)
    dt = np.diff(s[:, 0])
    acc, gyr = s[:, 1:4], s[:, 4:7]
    g = acc.mean(0)
    print(f'    {len(s)} samples, {1 / np.median(dt):.1f} Hz, gaps > 0.1 s: {(dt > 0.1).sum()}, temp {st.temp:.1f} C')
    print('    gyro  bias  [rad/s]  x {:+.4f}  y {:+.4f}  z {:+.4f}   ({:.2f} deg/min worst)'.format(
        *gyr.mean(0), math.degrees(np.abs(gyr.mean(0)).max()) * 60))
    print('    gyro  noise [rad/s]  x {:.4f}   y {:.4f}   z {:.4f}'.format(*gyr.std(0)))
    print('    accel mean [m/s^2]   x {:+.2f}  y {:+.2f}  z {:+.2f}   |g| {:.2f}'.format(*g, np.linalg.norm(g)))
    print('    accel noise [m/s^2]  x {:.3f}   y {:.3f}   z {:.3f}'.format(*acc.std(0)))
    up, frac = nearest_axis(g)
    print(f'    "up" is chip {up} (tilted {math.degrees(math.acos(min(1.0, frac))):.1f} deg from it)')
    bad = []
    if np.abs(gyr.mean(0)).max() > 0.01:
        bad.append('gyro bias > 0.01 rad/s: the firmware calibrated while the rover was moving - '
                   'power-cycle the ESP32 with the rover still (or leave it idle 3 s: it re-calibrates)')
    if gyr.std(0).max() > 0.02:
        bad.append('gyro noise high - loose mounting / vibration?')
    if not 9.0 < np.linalg.norm(g) < 10.6:
        bad.append(f'|g| = {np.linalg.norm(g):.2f}, expected ~9.8: accel scale or range setting wrong')
    R = level_matrix(g)                                     # chip -> levelled (z up, x/y arbitrary)

    # ------------------------------------------------------------------ 2. turn
    countdown(f'2/3 TURN: rotate the rover by hand ~90 deg LEFT (counter-clockwise from above), '
              f'then hold still. {a.turn:.0f} s')
    s = st.samples(a.turn)
    t = s[:, 0]
    gyr = s[:, 4:7] - 0.0                                   # firmware already removed the bias
    dts = np.diff(t, prepend=t[0])
    ang = np.degrees((gyr * dts[:, None]).sum(0))
    yaw = math.degrees(float(((gyr @ R.T)[:, 2] * dts).sum()))
    print('    integrated per chip axis [deg]:  x {:+.1f}  y {:+.1f}  z {:+.1f}'.format(*ang))
    print(f'    levelled yaw (what the EKF gets): {yaw:+.1f} deg   (peak rate {np.degrees(np.abs(gyr).max()):.0f} deg/s)')
    if abs(yaw) < 30:
        bad.append('turn not detected (< 30 deg) - repeat step 2 and turn further')
    elif yaw < 0:
        bad.append('LEFT turn gave NEGATIVE yaw: the gyro sign is wrong. Did you turn clockwise? '
                   'If not, the chip/firmware axes are mirrored - report this')
    else:
        print('    OK: left turn = positive yaw')

    # ------------------------------------------------------------------ 3. push
    axes = None
    if not a.skip_push:
        countdown(f'3/3 PUSH: push the rover ~0.5 m straight FORWARD and stop. {a.push:.0f} s')
        s = st.samples(a.push)
        lin = s[:, 1:4] @ R.T - np.array([0, 0, np.linalg.norm(g)])     # levelled, gravity removed
        dts = np.diff(s[:, 0], prepend=s[0, 0])
        vel = np.cumsum(lin[:, :2] * dts[:, None], 0)
        vel -= np.outer(np.linspace(0, 1, len(vel)), vel[-1])           # it ends at rest: remove drift
        k = int(np.argmax(np.hypot(vel[:, 0], vel[:, 1])))
        peak = vel[k]
        print(f'    peak horizontal speed {np.hypot(*peak):.2f} m/s')
        if np.abs(lin[:10, :2]).max() > 0.4:
            bad.append('the rover was already moving at GO - the forward axis may come out reversed; '
                       'repeat and start pushing only after GO')
        if np.hypot(*peak) < 0.05:
            bad.append('push not detected - repeat with a firmer push (or set imu_axes by eye)')
        else:
            fwd_chip = R.T @ np.array([peak[0], peak[1], 0.0])
            fwd_chip -= fwd_chip @ (g / np.linalg.norm(g)) * (g / np.linalg.norm(g))
            fx, ffrac = nearest_axis(fwd_chip)
            ux, _ = nearest_axis(g)
            vec = {a_: np.eye(3)[i] for i, a_ in enumerate('xyz')}
            sgn = lambda s_: (-1.0 if s_.startswith('-') else 1.0) * vec[s_.lstrip('-')]  # noqa: E731
            left = np.cross(sgn(ux), sgn(fx))
            lx, _ = nearest_axis(left)
            axes = f'{fx},{lx},{ux}'
            print(f'    forward is chip {fx} ({math.degrees(math.acos(min(1.0, ffrac))):.0f} deg off it)')

    # ------------------------------------------------------------------ summary
    print('\n================ result')
    for b in bad:
        print('  !! ' + b)
    if not bad:
        print('  gyro + accel look healthy')
    print('  esp32_bridge parameters:')
    if axes:
        print(f'    imu_axes:    "{axes}"')
    print(f'    imu_gravity: [{g[0]:.2f}, {g[1]:.2f}, {g[2]:.2f}]   (optional: skips levelling at start)')
    try:
        st.write(b'y')
    except OSError:
        pass


if __name__ == '__main__':
    main()
