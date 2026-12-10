#!/usr/bin/env python3
"""
Fake ESP32 for testing esp32_bridge.py without the rover: a TCP server that understands the
firmware's "M<left>,<right>\\n" commands (esp32/bt_rc_car/bt_rc_car.ino) and its 500 ms timeout.

  python3 fake_esp32.py [--port 5000]
  ros2 run rover4ws_hardware esp32_bridge.py --ros-args -p link:=127.0.0.1:5000

Prints every change of motor state, e.g.  "  1.23 s  L +134  R  +90"  and  "DRIVE TIMEOUT - STOPPED".
After the client sends 'Y' it streams fake MPU6050 lines at 50 Hz like the firmware:
"I,<ms>,ax,ay,az,gx,gy,gz,tempC" (level, gravity on +z; gyro z = 0.3 rad/s while turning left).
--tilted: mounted like the real PVC rover (chip X ~up, 17 deg tilt: gravity +9.6 x, -0.9 y, +3.1 z),
the yaw rate then shows up on all three chip axes - esp32_bridge must level it back to 0.3 on z.
"""
import argparse
import math
import re
import socket
import time

CMD = re.compile(rb'M(-?\d+),(-?\d+)\r?\n')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--port', type=int, default=5000)
    ap.add_argument('--tilted', action='store_true', help='real PVC rover mounting (chip X up, tilted)')
    ap.add_argument('--duration', type=float, default=0, help='exit after N s (0 = run forever)')
    args = ap.parse_args()
    srv = socket.socket()
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(('127.0.0.1', args.port))
    srv.listen(1)
    srv.settimeout(0.1)
    print(f'fake ESP32 listening on 127.0.0.1:{args.port}', flush=True)
    t0 = time.time()
    conn, buf = None, b''
    state, last_cmd, active, n = (0, 0), 0.0, False, 0
    imu, last_imu = False, 0.0
    while not args.duration or time.time() - t0 < args.duration:
        if conn is None:
            try:
                conn, addr = srv.accept()
                imu = False
                conn.settimeout(0.05)
                print(f'{time.time() - t0:6.2f} s  drive client connected from {addr[0]}', flush=True)
            except socket.timeout:
                pass
        else:
            try:
                data = conn.recv(256)
                if not data:
                    print(f'{time.time() - t0:6.2f} s  client disconnected', flush=True)
                    conn = None
                buf += data or b''
            except socket.timeout:
                pass
            except OSError:
                print(f'{time.time() - t0:6.2f} s  client connection reset', flush=True)
                conn = None
            if b'Y' in buf:
                imu = True
                print(f'{time.time() - t0:6.2f} s  IMU stream on', flush=True)
            if b'y' in buf:
                imu = False
            buf = buf.replace(b'Y', b'').replace(b'y', b'')
            now = time.time()
            if conn is not None and imu and now - last_imu >= 0.02:
                last_imu = now
                gz = 0.3 if state[1] > state[0] else -0.3 if state[0] > state[1] else 0.0
                try:
                    if args.tilted:
                        g = (9.6, -0.9, 3.1)
                        n_ = math.sqrt(sum(c * c for c in g))
                        acc = g
                        gyr = tuple(gz * c / n_ for c in g)         # yaw about true "up"
                    else:
                        acc, gyr = (0.050, -0.020, 9.810), (0.0010, -0.0020, gz)
                    conn.sendall((f'I,{int((now - t0) * 1000)},' + ','.join(f'{c:.3f}' for c in acc) + ','
                                  + ','.join(f'{c:.4f}' for c in gyr) + ',31.5\n').encode())
                except OSError:
                    conn = None
            for m in CMD.finditer(buf):
                left = max(-255, min(255, int(m.group(1))))
                right = max(-255, min(255, int(m.group(2))))
                n += 1
                last_cmd, active = time.time(), True
                if (left, right) != state:
                    state = (left, right)
                    print(f'{time.time() - t0:6.2f} s  L {left:+4d}  R {right:+4d}', flush=True)
            if b'\n' in buf:
                buf = buf[buf.rfind(b'\n') + 1:]
        if active and time.time() - last_cmd > 0.5:          # firmware's DRIVE_TIMEOUT_MS
            print(f'{time.time() - t0:6.2f} s  DRIVE TIMEOUT - STOPPED', flush=True)
            state, active = (0, 0), False
    print(f'received {n} commands', flush=True)


if __name__ == '__main__':
    main()
