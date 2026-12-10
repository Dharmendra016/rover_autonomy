#!/usr/bin/env python3
"""
Rover camera -> ROS (/camera/image_raw rgb8, /camera/camera_info), following the approach of
~/aisense/rover/pi3/camera.py: a background thread keeps only the newest frame and a frame
older than `max_age` is never published (acting on a stale image is worse than not acting).

  source:=usb                       first USB webcam (V4L2, MJPEG)      <- recommended for driving
  source:=/dev/video0               a specific webcam
  source:=rtsp://...                a network camera, e.g. the CCTV (runs 1-2 s behind: not for driving)
  source:=http://127.0.0.1:8081/    the rover-camrec recorder's live feed

Intrinsics: from `calibration_file` (camera_calibration YAML) if given, otherwise an ideal
pinhole from `hfov` (approximate - calibrate the camera before trusting distances).
Frames are resized to `width` x `height` (default 640 x 480).
"""
import array
import glob
import math
import os
import re
import threading
import time

import cv2
import numpy as np
import rclpy
import rclpy.time
from rclpy.node import Node
from sensor_msgs.msg import CameraInfo, Image

SKIP_NAMES = ('bcm2835', 'unicam', 'rpivid', 'pispbe', 'codec', 'isp')


class Grabber:
    """Newest frame from a webcam or a stream, reopened automatically when it drops."""

    def __init__(self, source, cap_w, cap_h, logger, rtsp_transport='udp', max_late=0.15):
        self.source, self.size, self.log = source, (cap_w, cap_h), logger
        self.rtsp_transport = rtsp_transport
        self.max_late = max_late
        self.lock = threading.Lock()
        self.frame, self.frame_t, self.count = None, 0.0, 0
        self.dropped = 0                 # late frames thrown away (stall backlog), for the stats log
        self.running = True
        self.is_stream = not (source == 'usb' or source.startswith('/dev/video') or source.isdigit())
        if self.is_stream:
            os.environ['OPENCV_FFMPEG_CAPTURE_OPTIONS'] = \
                f'rtsp_transport;{self.rtsp_transport}|fflags;nobuffer|flags;low_delay|max_delay;0'
            os.environ.setdefault('OPENCV_FFMPEG_LOGLEVEL', '8')
        self.gen, self.cap, self.stall_s, self.restart_t = 0, None, 4.0, 0.0
        threading.Thread(target=self.loop, daemon=True).start()
        if self.is_stream:
            threading.Thread(target=self.watchdog, daemon=True).start()

    def candidates(self):
        if self.source != 'usb':
            return [self.source]
        found = []
        for path in sorted(glob.glob('/dev/video*'), key=lambda p: int(re.sub(r'\D', '', p) or 0)):
            try:
                with open(f'/sys/class/video4linux/{os.path.basename(path)}/name') as f:
                    name = f.read().strip().lower()
            except OSError:
                name = ''
            if not any(s in name for s in SKIP_NAMES):
                found.append(path)
        return found

    def open(self):
        for dev in self.candidates():
            if dev.startswith('/dev/video') or dev.isdigit():
                cap = cv2.VideoCapture(int(dev) if dev.isdigit() else dev, cv2.CAP_V4L2)
                if cap.isOpened():
                    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.size[0])
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.size[1])
                    cap.set(cv2.CAP_PROP_FPS, 30)
                    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            else:
                cap = cv2.VideoCapture(dev, cv2.CAP_FFMPEG, [
                    cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 10000, cv2.CAP_PROP_READ_TIMEOUT_MSEC, 2000,
                    cv2.CAP_PROP_N_THREADS, 1])
            if cap.isOpened():
                ok, frame = cap.read()
                if ok:
                    return cap, dev, frame
            cap.release()
        return None, None, None

    def loop(self):
        """Reader thread for one connection generation; a newer generation makes it exit."""
        gen = self.gen
        failures = 0
        while self.running and gen == self.gen:
            cap, dev, frame = self.open()
            if cap is None:
                failures += 1
                if failures == 1 or failures % 10 == 0:
                    self.log.warn(f'camera {self.source!r}: not available (attempt {failures}), retrying')
                time.sleep(1.0)
                continue
            self.log.info(f'camera: {dev} {frame.shape[1]}x{frame.shape[0]}')
            failures = 0
            self.cap = cap
            if self.is_stream:
                frame = self.skip_backlog(cap, gen)
                if frame is None:
                    self.log.warn('camera: stream lost while connecting, reopening')
                    cap.release()
                    continue
            # Late-frame filter (as in ~/aisense/rover/pi3/camera.py). The AMB82's Wi-Fi goes silent
            # ~1.2 s every ~21 s (measured 2026-12-09; pings stall too, the encoder does not); the
            # frames held back then arrive in one ~40 ms burst, looking new. Compare each frame's
            # stream time with our clock: the smallest (arrival - stream time) is the link's normal
            # delay; a frame further behind than `max_late` is backlog and is dropped.
            timed = str(dev).startswith('rtsp')        # HTTP MJPEG has no real timestamps
            base_lag, last_t, late_since = None, time.time(), None
            stats_t, stats_n, stats_drop = time.time(), self.count, self.dropped
            first = True
            while self.running and gen == self.gen:
                if not first:
                    ok, frame = cap.read()
                    if not ok:
                        self.log.warn('camera: read failed (unplugged / stream lost), reopening')
                        break
                first = False
                now, excess = time.time(), 0.0
                if timed:
                    pts = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
                    if pts > 0:
                        lag = now - pts
                        # creep the baseline up slowly so camera/Jetson clock drift isn't read as lateness
                        base_lag = lag if base_lag is None else min(base_lag + 0.01 * (now - last_t), lag)
                        last_t = now
                        excess = lag - base_lag
                if excess > self.max_late:
                    self.dropped += 1
                    late_since = late_since or now
                    if now - late_since > 1.0:          # a backlog burst lasts ~40 ms: this is a
                        self.log.warn('camera: stream clock jumped, re-learning its delay')
                        base_lag, late_since = None, None   # timestamp jump, not lateness
                    continue
                late_since = None
                with self.lock:
                    # stamp with when the frame should have arrived, not when the backlog came in
                    self.frame, self.frame_t, self.count = frame, now - excess, self.count + 1
                if self.is_stream and now - stats_t > 60.0:
                    self.log.info(f'camera: {(self.count - stats_n) / (now - stats_t):.1f} fps, '
                                  f'{self.dropped - stats_drop} late frames dropped in the last '
                                  f'{now - stats_t:.0f} s')
                    stats_t, stats_n, stats_drop = now, self.count, self.dropped
            cap.release()

    def skip_backlog(self, cap, gen):
        """Right after connecting, FFmpeg hands over the frames it buffered while the session was set
        up (~1.7 s on the AMB82) as fast as it can decode them. Read through them: the first read
        that has to wait for the camera returns a live frame. None if the stream drops."""
        frame, deadline = None, time.time() + 3.0
        while self.running and gen == self.gen and time.time() < deadline:
            t = time.time()
            ok, frame = cap.read()
            if not ok:
                return None
            if time.time() - t > 0.02:                # backlog reads return in 1-6 ms
                return frame
        return frame

    def watchdog(self):
        """A network stream can stall with cap.read() blocked forever (seen on the AMB82 over weak
        Wi-Fi). If no frame for `stall_s`, abandon that reader and start a fresh connection."""
        # The AMB82 serves one RTSP client at a time and keeps feeding a session that was not
        # closed: reconnecting every few seconds piles up sessions and it never recovers.
        # So: close the old session first (wait up to 3 s), and back off 4 -> 8 -> 16 -> 30 s.
        backoff = self.stall_s
        while self.running:
            time.sleep(1.0)
            if self.frame_t and time.time() - self.frame_t < 1.0:
                backoff = self.stall_s                     # frames flowing again: reset
            if self.frame_t and time.time() - self.frame_t > self.stall_s \
                    and time.time() - self.restart_t > backoff:
                self.log.warn(f'camera: no frame for {time.time() - self.frame_t:.0f} s - '
                              f'reconnecting (next try in {min(2 * backoff, 30):.0f} s if still dead)')
                self.restart_t = time.time()
                backoff = min(2 * backoff, 30.0)
                self.gen += 1
                old, self.cap = self.cap, None
                if old is not None:
                    t = threading.Thread(target=old.release, daemon=True)   # sends RTSP TEARDOWN
                    t.start()
                    t.join(3.0)
                threading.Thread(target=self.loop, daemon=True).start()

    def close(self):
        """Stop and close the stream properly (RTSP TEARDOWN), so the camera frees the session."""
        self.running = False
        self.gen += 1
        cap, self.cap = self.cap, None
        if cap is not None:
            t = threading.Thread(target=cap.release, daemon=True)
            t.start()
            t.join(3.0)

    def latest(self, max_age):
        with self.lock:
            if self.frame is None or time.time() - self.frame_t > max_age:
                return None, self.count
            return self.frame, self.count


class CameraNode(Node):

    def __init__(self):
        super().__init__('camera')
        p = self.declare_parameter
        p('source', 'usb')
        p('capture_width', 640)
        p('capture_height', 480)
        p('width', 640)
        p('height', 480)
        p('hfov', 1.22)                  # rad, used when there is no calibration file (~70 deg webcam)
        p('calibration_file', '')        # camera_calibration ost.yaml
        p('frame_id', 'camera_optical_frame')
        p('rotate', 'none')              # none | cw | ccw | 180  (camera mounted sideways)
        p('max_age', 0.5)                # s - never publish an older frame
        p('rtsp_transport', 'udp')        # udp avoids TCP head-of-line stalls on the rover Wi-Fi
        p('max_late', 0.15)              # s: drop RTSP frames this far behind the link's normal delay
        p('rate', 30.0)
        p('lens_file', '')               # division-model lens (config/amb82_lens.yaml): undistort to pinhole
        p('latency', 0.0)                # s: stamp = arrival time - latency (AMB82 over Wi-Fi ~0.4 s)
        gp = lambda n: self.get_parameter(n).value  # noqa: E731
        self.W, self.H = gp('width'), gp('height')
        self.frame_id, self.max_age = gp('frame_id'), gp('max_age')
        self.rotate = {'none': None, 'cw': cv2.ROTATE_90_CLOCKWISE,
                       'ccw': cv2.ROTATE_90_COUNTERCLOCKWISE, '180': cv2.ROTATE_180}[gp('rotate')]
        self.latency = float(gp('latency'))
        self.lens = None
        if gp('lens_file'):
            self.lens = self.load_lens(gp('lens_file'))
            self.info = self.lens_info()
        else:
            self.info = self.make_info(gp('hfov'), gp('calibration_file'))
        self.grab = Grabber(str(gp('source')), gp('capture_width'), gp('capture_height'), self.get_logger(),
                           str(gp('rtsp_transport')), float(gp('max_late')))
        self.pub_img = self.create_publisher(Image, '/camera/image_raw', 2)
        self.pub_info = self.create_publisher(CameraInfo, '/camera/camera_info', 2)
        self.last_count = -1
        self.stale_warn = 0.0
        self.create_timer(1.0 / gp('rate'), self.tick)

    def make_info(self, hfov, path):
        info = CameraInfo()
        info.width, info.height = self.W, self.H
        info.distortion_model = 'plumb_bob'
        if path:
            import yaml
            with open(path) as f:
                c = yaml.safe_load(f)
            sx, sy = self.W / c['image_width'], self.H / c['image_height']
            k = c['camera_matrix']['data']
            info.k = [k[0] * sx, 0.0, k[2] * sx, 0.0, k[4] * sy, k[5] * sy, 0.0, 0.0, 1.0]
            info.d = list(c['distortion_coefficients']['data'])
            self.get_logger().info(f'intrinsics from {path}')
        else:
            f = (self.W / 2) / math.tan(hfov / 2)
            info.k = [f, 0.0, self.W / 2, 0.0, f, self.H / 2, 0.0, 0.0, 1.0]
            info.d = [0.0] * 5
            self.get_logger().warn(f'no calibration file - ideal pinhole from hfov {math.degrees(hfov):.0f} deg '
                                   '(distances are approximate until the camera is calibrated)')
        info.r = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
        info.p = [info.k[0], 0.0, info.k[2], 0.0, 0.0, info.k[4], info.k[5], 0.0, 0.0, 0.0, 1.0, 0.0]
        return info

    def load_lens(self, path):
        import yaml
        with open(path) as f:
            c = yaml.safe_load(f)
        lam, f_in, f_out = float(c['lambda']), float(c['f_in']), float(c['f_out'])
        sw, sh = c['image_width'], c['image_height']
        W, H = self.W, self.H
        s = W / sw                                    # lens model scaled to the output size
        lam, f_in, f_out = lam / (s * s), f_in * s, f_out * s
        cx, cy = W / 2, H / 2
        xs, ys = np.meshgrid(np.arange(W), np.arange(H))
        ux, uy = (xs - cx) * f_in / f_out, (ys - cy) * f_in / f_out
        ru = np.hypot(ux, uy)
        disc = np.maximum(1 - 4 * lam * ru * ru, 0)
        with np.errstate(invalid='ignore', divide='ignore'):
            rd = np.where(np.abs(lam * ru) > 1e-12, (1 - np.sqrt(disc)) / (2 * lam * ru), ru)
            k = np.where(ru > 1e-9, rd / ru, 1.0)
        self.f_out = f_out
        self.get_logger().info(f'lens {path}: undistorting to pinhole f={f_out:.0f} px '
                               f'(HFOV {math.degrees(2 * math.atan(W / 2 / f_out)):.0f} deg)')
        return ((ux * k + cx).astype(np.float32), (uy * k + cy).astype(np.float32))

    def lens_info(self):
        info = CameraInfo()
        info.width, info.height = self.W, self.H
        info.distortion_model = 'plumb_bob'
        f = self.f_out
        info.k = [f, 0.0, self.W / 2, 0.0, f, self.H / 2, 0.0, 0.0, 1.0]
        info.d = [0.0] * 5
        info.r = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
        info.p = [f, 0.0, self.W / 2, 0.0, 0.0, f, self.H / 2, 0.0, 0.0, 0.0, 1.0, 0.0]
        return info

    def tick(self):
        frame, count = self.grab.latest(self.max_age)
        if frame is None:
            if self.grab.count and time.time() - self.stale_warn > 2.0:
                self.stale_warn = time.time()
                self.get_logger().warn('camera frames are stale - not publishing (perception will stop the rover)')
            return
        if count == self.last_count:
            return
        self.last_count = count
        if self.rotate is not None:
            frame = cv2.rotate(frame, self.rotate)
        if frame.shape[1] != self.W or frame.shape[0] != self.H:
            frame = cv2.resize(frame, (self.W, self.H), interpolation=cv2.INTER_AREA)
        if self.lens is not None:
            frame = cv2.remap(frame, self.lens[0], self.lens[1], cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        # stamp = when the scene looked like this: arrival time minus the measured camera delay,
        # so TF lookups place obstacles where the rover was when the frame was taken
        t = self.grab.frame_t - self.latency
        stamp = rclpy.time.Time(seconds=t).to_msg()
        msg = Image()
        msg.header.stamp, msg.header.frame_id = stamp, self.frame_id
        msg.height, msg.width, msg.encoding, msg.step = self.H, self.W, 'rgb8', 3 * self.W
        msg.data = array.array('B', rgb.tobytes())
        self.pub_img.publish(msg)
        self.info.header.stamp, self.info.header.frame_id = stamp, self.frame_id
        self.pub_info.publish(self.info)


def main():
    rclpy.init()
    node = CameraNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.grab.close()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
