#!/usr/bin/env python3
"""Record the rover's own motion through its camera, for self-calibration (no ROS, no targets).

    python3 selfcal_record.py latency          # 4 short spin pulses: command -> image-motion delay
    python3 selfcal_record.py spin --pwm 140 --secs 14   # spin in place > 1 full turn (focal length, yaw rate)
    python3 selfcal_record.py drive --pwm 130 --secs 2.5 # straight forward (speed calibration)

Talks to the ESP32 directly over Wi-Fi ("M<l>,<r>", resent every 100 ms) and records every camera
frame with its arrival time into recordings/selfcal-<mode>-<time>.npz. Analyse with selfcal_analyse.py.
Stop rover-teleop first (only one program may hold the ESP32 link).
"""
import argparse
import os
import socket
import threading
import time

import cv2
import numpy as np

ESP32 = ('10.42.0.51', 5000)
CAM = 'rtsp://10.42.0.50:554'
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'recordings')


class Recorder:
    def __init__(self, url):
        os.environ['OPENCV_FFMPEG_CAPTURE_OPTIONS'] = \
            'rtsp_transport;udp|fflags;nobuffer|flags;low_delay|max_delay;0'
        os.environ.setdefault('OPENCV_FFMPEG_LOGLEVEL', '-8')
        self.cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
        assert self.cap.isOpened(), 'camera not reachable'
        self.frames, self.times, self.rec = [], [], False
        self.running = True
        self.last_t = 0.0
        threading.Thread(target=self.loop, daemon=True).start()

    def loop(self):
        while self.running:
            ok, f = self.cap.read()
            t = time.time()
            if not ok:
                continue
            self.last_t = t
            if self.rec:
                self.frames.append(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY))
                self.times.append(t)


class Drive:
    def __init__(self):
        self.sock = socket.create_connection(ESP32, timeout=3)
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.cmd = (0, 0)
        self.events = []  # (time, left, right) of every change
        self.running = True
        threading.Thread(target=self.loop, daemon=True).start()

    def set(self, l, r):
        t = time.time()
        self.sock.sendall(f'M{l},{r}\n'.encode())
        self.cmd = (l, r)
        self.events.append((t, l, r))

    def loop(self):
        while self.running:
            l, r = self.cmd
            try:
                self.sock.sendall(f'M{l},{r}\n'.encode())
            except OSError:
                pass
            time.sleep(0.1)

    def close(self):
        for _ in range(3):
            self.set(0, 0)
            time.sleep(0.05)
        self.running = False
        self.sock.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['latency', 'spin', 'drive', 'still', 'turns'])
    ap.add_argument('--pwm', type=int, default=140)
    ap.add_argument('--secs', type=float, default=14.0)
    a = ap.parse_args()
    rec = Recorder(CAM)
    t0 = time.time()
    while rec.last_t == 0.0:
        if time.time() - t0 > 15:
            raise SystemExit('no camera frames')
        time.sleep(0.05)
    time.sleep(1.0)                      # let the stream settle
    drv = Drive() if a.mode != 'still' else None
    rec.rec = True
    try:
        if a.mode == 'still':
            time.sleep(a.secs)
        elif a.mode == 'latency':
            for i in range(4):
                time.sleep(1.5)
                s = 1 if i % 2 == 0 else -1
                drv.set(-s * a.pwm, s * a.pwm)
                time.sleep(0.4)
                drv.set(0, 0)
            time.sleep(2.0)
        elif a.mode == 'spin':
            time.sleep(1.5)
            drv.set(-a.pwm, a.pwm)       # left back, right forward = turn left (CCW)
            time.sleep(a.secs)
            drv.set(0, 0)
            time.sleep(2.0)
        elif a.mode == 'turns':
            for s in (1, -1):
                time.sleep(1.5)
                drv.set(-s * a.pwm, s * a.pwm)
                time.sleep(a.secs)
                drv.set(0, 0)
            time.sleep(2.0)
        elif a.mode == 'drive':
            time.sleep(1.5)
            drv.set(a.pwm, a.pwm)
            time.sleep(a.secs)
            drv.set(0, 0)
            time.sleep(2.0)
    finally:
        if drv:
            drv.close()
        rec.rec = False
        rec.running = False
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, f'selfcal-{a.mode}-{time.strftime("%Y%m%d-%H%M%S")}.npz')
    ev = np.array(drv.events if drv else [], dtype=np.float64).reshape(-1, 3)
    np.savez_compressed(path, frames=np.array(rec.frames), times=np.array(rec.times), events=ev,
                        pwm=a.pwm, mode=a.mode)
    dt = np.diff(rec.times)
    print(f'saved {path}: {len(rec.frames)} frames, {1/np.median(dt):.1f} fps, max gap {dt.max()*1000:.0f} ms')


if __name__ == '__main__':
    main()
