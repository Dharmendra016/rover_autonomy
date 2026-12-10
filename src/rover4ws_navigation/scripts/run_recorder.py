#!/usr/bin/env python3
"""
Records what the rover PERCEIVES and COMPUTES during a run, for later analysis and for the
"what the robot sees and thinks" video (tools/render_run.py). Light on purpose: files are
written by a background thread, images are compressed, the map is saved at 2 Hz.

One folder per run: <out_root>/<YYYYmmdd-HHMMSS>[-sim]/
  frames/<stamp>_cam.jpg      camera image perception used (JPEG)
  frames/<stamp>_depth.png    metric depth, uint16 mm, half resolution
  frames/<stamp>_lbl.png      0 unknown / 1 drivable ground / 2 obstacle (perception stride grid)
  maps/<stamp>.png            /local_map (0 free, 100 occupied, 255 unknown), odom frame
  frames.jsonl  maps.jsonl  freespace.jsonl  objects.jsonl  plans.jsonl  events.jsonl
  telemetry.jsonl             10 Hz: pose (odom), velocities through the command chain, governor,
                              safety state, IMU, Nav2 feedback, perception floor fit
  candidates.jsonl            5 Hz (2026-12-09): pvc_navigator's scored headings / tried arcs / choice
  navpath.jsonl               the path the navigator is following (/navigator/path), odom
  mppi.jsonl                  planner:=mppi only: sampled rollouts (subsampled) + optimal trajectory
  -> tools/render_views.py makes the per-view videos + the combined video from all of this
  meta.json, config/          start time, mode, copies of the configs in use
Stops writing images (telemetry continues) when the disk has less than `min_free_gb`.
"""
import json
import math
import os
import queue
import shutil
import threading
import time
from collections import deque

import cv2
import numpy as np
import rclpy
from action_msgs.msg import GoalStatusArray
from geometry_msgs.msg import PolygonStamped, PoseStamped, Twist
from nav2_msgs.action import NavigateToPose
from nav_msgs.msg import OccupancyGrid, Odometry, Path
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image, Imu
from std_msgs.msg import Float32MultiArray, String
from tf2_ros import Buffer, TransformListener
from vision_msgs.msg import Detection3DArray
from visualization_msgs.msg import MarkerArray

BE = QoSProfile(depth=5, reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST)
STATUS = {1: 'accepted', 2: 'executing', 3: 'canceling', 4: 'succeeded', 5: 'canceled', 6: 'aborted'}


def tsec(stamp):
    return stamp.sec + 1e-9 * stamp.nanosec


def skey(stamp):
    return f'{stamp.sec}.{stamp.nanosec:09d}'


def yaw_of(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


def img_np(msg):
    if msg.encoding == '32FC1':
        return np.frombuffer(msg.data, np.float32).reshape(msg.height, msg.width)
    ch = {'mono8': 1, 'rgb8': 3, 'bgr8': 3}[msg.encoding]
    a = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.step // ch if ch == 1 else msg.width, ch)
    a = a[:, :msg.width]
    if msg.encoding == 'rgb8':
        a = a[..., ::-1]
    return a if ch == 3 else a[..., 0]


class RunRecorder(Node):
    def __init__(self):
        super().__init__('run_recorder')
        p = self.declare_parameter
        p('out_root', os.path.expanduser('~/rover_runs/runs'))
        p('mode', 'real')                 # real | sim | dry - only goes into the folder name / meta
        p('min_free_gb', 3.0)
        p('map_hz', 2.0)
        p('telemetry_hz', 10.0)
        p('odom_frame', 'odom')
        p('base_frame', 'base_footprint')
        p('config_dir', '')               # copied into the run folder
        gp = lambda n: self.get_parameter(n).value  # noqa: E731
        mode = gp('mode')
        name = time.strftime('%Y%m%d-%H%M%S') + ('' if mode == 'real' else f'-{mode}')
        self.dir = os.path.join(gp('out_root'), name)
        for d in ('frames', 'maps'):
            os.makedirs(os.path.join(self.dir, d), exist_ok=True)
        latest = os.path.join(gp('out_root'), 'latest')
        try:
            if os.path.islink(latest):
                os.remove(latest)
            os.symlink(self.dir, latest)
        except OSError:
            pass
        if gp('config_dir') and os.path.isdir(gp('config_dir')):
            shutil.copytree(gp('config_dir'), os.path.join(self.dir, 'config'), dirs_exist_ok=True)
        with open(os.path.join(self.dir, 'meta.json'), 'w') as f:
            json.dump({'start': time.strftime('%Y-%m-%d %H:%M:%S'), 'mode': mode, 'start_unix': time.time()}, f)
        self.min_free = gp('min_free_gb') * 1e9
        self.odom, self.base = gp('odom_frame'), gp('base_frame')
        self.images_on = True

        self.files = {}
        self.q = queue.Queue(maxsize=300)
        self.n_drop = 0
        threading.Thread(target=self.writer, daemon=True).start()

        self.tfb = Buffer()
        self.tfl = TransformListener(self.tfb, self)
        self.cams = deque(maxlen=40)          # (stamp key, msg) waiting for their depth
        self.st = {}                          # latest values for the telemetry row
        self.last_map_t = 0.0
        self.map_period = 1.0 / gp('map_hz')
        self.n_frames = 0
        self.last_safety = None

        # 2026-12-09: real message rates (counted before any throttling) + Jetson load, 1 Hz in
        # telemetry 'hz' / 'sys' -> shown in the videos (render_views.py)
        self.cnt = {k: 0 for k in ('cam', 'perc', 'map', 'nav', 'cmd', 'imu')}
        self.lat = []                          # perception latency: arrival - capture stamp (s)
        self.t_rate, self.cpu_prev = time.time(), None

        sub = self.create_subscription
        sub(Image, '/camera/image_raw', lambda m: (self.count('cam'), self.cams.append((skey(m.header.stamp), m))), BE)
        sub(Image, '/perception/depth', self.on_depth, BE)
        sub(Image, '/perception/labels', self.on_labels, BE)
        sub(Detection3DArray, '/perception/objects', self.on_objects, BE)
        sub(Float32MultiArray, '/perception/scale_fit', lambda m: self.st.__setitem__('fit', list(m.data)), BE)
        sub(PolygonStamped, '/perception/freespace', self.on_freespace, BE)
        sub(OccupancyGrid, '/local_map', self.on_map, BE)
        sub(Path, '/plan', self.on_plan, 5)
        sub(Path, '/navigator/path', lambda m: self.on_plan(m, 'navpath.jsonl'), 5)
        self.last_cand = self.last_mppi = 0.0
        sub(String, '/navigator/candidates', self.on_candidates, 10)
        sub(MarkerArray, '/trajectories', self.on_mppi, 2)          # Nav2 MPPI (visualize: true)
        sub(Odometry, '/odometry/filtered', self.on_odom, BE)
        sub(Imu, '/imu/data', self.on_imu, BE)
        for topic, key in (('/cmd_vel_nav', 'cmd_nav'), ('/cmd_vel_smoothed', 'cmd_smooth'),
                           ('/cmd_vel_safe', 'cmd_safe'), ('/cmd_vel', 'cmd')):
            sub(Twist, topic, lambda m, k=key: self.st.__setitem__(k, [round(m.linear.x, 3), round(m.angular.z, 3)]), 10)
        sub(Float32MultiArray, '/governor/state', lambda m: self.st.__setitem__('gov', [round(v, 3) for v in m.data]), 10)
        sub(String, '/safety/state', self.on_safety, 10)
        # 2026-12-04: navigator decision (mode, chosen direction, why) + motor yaw loop
        sub(String, '/navigator/state', self.on_nav_state, 10)
        sub(Float32MultiArray, '/rover/drive_state',
            lambda m: self.st.__setitem__('drive', [round(v, 3) for v in m.data]), 10)
        sub(NavigateToPose.Impl.FeedbackMessage, '/navigate_to_pose/_action/feedback', self.on_feedback, 10)
        sub(GoalStatusArray, '/navigate_to_pose/_action/status', self.on_status, 10)
        sub(PoseStamped, '/goal_pose_rviz', lambda m: self.event('rviz_goal', x=m.pose.position.x, y=m.pose.position.y), 5)
        self.create_timer(1.0 / gp('telemetry_hz'), self.telemetry)
        self.create_timer(1.0, self.rates)
        sub(Twist, '/cmd_vel', lambda m: self.count('cmd'), 10)
        self.create_timer(10.0, self.check_disk)
        self.goal_status = {}
        self.event('start', mode=mode)
        self.get_logger().info(f'recording to {self.dir}')

    # ------------------------------------------------------------------ output
    def writer(self):
        while True:
            kind, a, b = self.q.get()
            try:
                if kind == 'img':
                    cv2.imwrite(a, b[0], b[1])
                else:
                    f = self.files.get(a)
                    if f is None:
                        f = self.files[a] = open(os.path.join(self.dir, a), 'a', buffering=1)
                    f.write(b + '\n')
            except Exception as e:  # noqa: BLE001
                self.get_logger().warn(f'write failed: {e}', throttle_duration_sec=10.0)

    def put(self, kind, a, b):
        try:
            self.q.put_nowait((kind, a, b))
        except queue.Full:
            self.n_drop += 1
            if self.n_drop % 50 == 1:
                self.get_logger().warn(f'recorder behind: {self.n_drop} items dropped')

    def jl(self, fname, row):
        self.put('jl', fname, json.dumps(row, separators=(',', ':')))

    def event(self, kind, **kw):
        self.jl('events.jsonl', {'t': round(self.now(), 3), 'event': kind, **kw})

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def check_disk(self):
        free = shutil.disk_usage(self.dir).free
        if self.images_on and free < self.min_free:
            self.images_on = False
            self.get_logger().error(f'disk almost full ({free / 1e9:.1f} GB): images no longer recorded')
            self.event('images_off', free_gb=round(free / 1e9, 2))

    def pose(self, stamp=None):
        try:
            t = self.tfb.lookup_transform(self.odom, self.base, stamp or rclpy.time.Time()).transform
            return [round(t.translation.x, 3), round(t.translation.y, 3), round(yaw_of(t.rotation), 4)]
        except Exception:  # noqa: BLE001
            return None

    # ------------------------------------------------------------------ perception
    def count(self, k):
        self.cnt[k] += 1

    def rates(self):
        now = time.time()
        dt = max(1e-3, now - self.t_rate)
        hz = {k: round(v / dt, 1) for k, v in self.cnt.items()}
        if self.lat:
            hz['perc_lat'] = round(float(np.median(self.lat)), 2)
        self.cnt = {k: 0 for k in self.cnt}
        self.lat, self.t_rate = [], now
        self.st['hz'] = hz
        sysd = {}
        try:
            with open('/proc/stat') as f:
                v = [float(x) for x in f.readline().split()[1:8]]
            idle, tot = v[3] + v[4], sum(v)
            if self.cpu_prev:
                sysd['cpu'] = round(100.0 * (1 - (idle - self.cpu_prev[0]) / max(1.0, tot - self.cpu_prev[1])))
            self.cpu_prev = (idle, tot)
        except (OSError, ValueError):
            pass
        for key, path, scale in (('gpu', '/sys/devices/platform/gpu.0/load', 0.1),
                                 ('temp', '/sys/class/thermal/thermal_zone0/temp', 0.001)):
            try:
                with open(path) as f:
                    sysd[key] = round(float(f.read().strip()) * scale)
            except (OSError, ValueError):
                pass
        self.st['sys'] = sysd

    def on_depth(self, msg):
        self.count('perc')
        self.lat.append(self.get_clock().now().nanoseconds * 1e-9 - tsec(msg.header.stamp))
        k = skey(msg.header.stamp)
        cam = next((m for kk, m in self.cams if kk == k), None)
        row = {'t': round(tsec(msg.header.stamp), 3), 'key': k,
               'pose': self.pose(rclpy.time.Time.from_msg(msg.header.stamp)) or self.pose()}
        if self.images_on:
            Z = img_np(msg)
            Zm = cv2.resize(np.clip(Z * 1000.0, 0, 65535).astype(np.uint16),
                            (msg.width // 2, msg.height // 2), interpolation=cv2.INTER_NEAREST)
            self.put('img', os.path.join(self.dir, 'frames', f'{k}_depth.png'), (Zm, [cv2.IMWRITE_PNG_COMPRESSION, 1]))
            row['depth'] = f'frames/{k}_depth.png'
            if cam is not None:
                self.put('img', os.path.join(self.dir, 'frames', f'{k}_cam.jpg'),
                         (np.ascontiguousarray(img_np(cam)), [cv2.IMWRITE_JPEG_QUALITY, 85]))
                row['cam'] = f'frames/{k}_cam.jpg'
        self.n_frames += 1
        self.jl('frames.jsonl', row)

    def on_labels(self, msg):
        if self.images_on:
            k = skey(msg.header.stamp)
            self.put('img', os.path.join(self.dir, 'frames', f'{k}_lbl.png'), (img_np(msg).copy(), []))

    def on_objects(self, msg):
        objs = []
        for d in msg.detections:
            if not d.results:
                continue
            h = d.results[0]
            name, _, box = d.id.partition('|')
            objs.append({'cls': h.hypothesis.class_id, 'score': round(h.hypothesis.score, 2),
                         'xyz': [round(h.pose.pose.position.x, 2), round(h.pose.pose.position.y, 2),
                                 round(h.pose.pose.position.z, 2)],
                         'box': [int(v) for v in box.split(',')] if box else None})
        if objs:
            self.jl('objects.jsonl', {'t': round(tsec(msg.header.stamp), 3), 'key': skey(msg.header.stamp), 'objects': objs})

    def on_freespace(self, msg):
        pts = [[round(p.x, 2), round(p.y, 2)] for p in msg.polygon.points]
        self.jl('freespace.jsonl', {'t': round(tsec(msg.header.stamp), 3), 'poly': pts,
                                    'pose': self.pose(rclpy.time.Time.from_msg(msg.header.stamp))})

    # ------------------------------------------------------------------ map / plan
    def on_map(self, msg):
        self.count('map')
        t = tsec(msg.header.stamp)
        if t - self.last_map_t < self.map_period:
            return
        self.last_map_t = t
        g = np.array(msg.data, np.int8).reshape(msg.info.height, msg.info.width).astype(np.int16)
        img = np.where(g < 0, 255, g).astype(np.uint8)
        k = skey(msg.header.stamp)
        if self.images_on:
            self.put('img', os.path.join(self.dir, 'maps', f'{k}.png'), (img, [cv2.IMWRITE_PNG_COMPRESSION, 3]))
        self.jl('maps.jsonl', {'t': round(t, 3), 'file': f'maps/{k}.png', 'frame': msg.header.frame_id,
                               'res': msg.info.resolution, 'origin': [msg.info.origin.position.x, msg.info.origin.position.y],
                               'size': [msg.info.width, msg.info.height]})

    def to_odom(self, frame):
        """(c, s, tx, ty) of frame -> odom (identity if unknown)."""
        if not frame or frame == self.odom:
            return 1.0, 0.0, 0.0, 0.0
        try:
            tr = self.tfb.lookup_transform(self.odom, frame, rclpy.time.Time()).transform
            return math.cos(yaw_of(tr.rotation)), math.sin(yaw_of(tr.rotation)), tr.translation.x, tr.translation.y
        except Exception:  # noqa: BLE001
            return 1.0, 0.0, 0.0, 0.0

    def on_plan(self, msg, fname='plans.jsonl'):
        if not msg.poses:
            return
        c, s, tx, ty = self.to_odom(msg.header.frame_id)   # plans are in map; store them in odom like everything else
        P = msg.poses[::4] + [msg.poses[-1]]
        pts = [[round(c * q.pose.position.x - s * q.pose.position.y + tx, 2),
                round(s * q.pose.position.x + c * q.pose.position.y + ty, 2)] for q in P]
        self.jl(fname, {'t': round(self.now(), 3), 'pts': pts})

    def on_candidates(self, msg):
        now = self.now()
        if now - self.last_cand < 0.19:          # 5 Hz is plenty for the video
            return
        self.last_cand = now
        try:
            d = json.loads(msg.data)
        except ValueError:
            return
        d['t'] = round(now, 3)
        if d.get('frame') not in (None, self.odom):
            c, s, tx, ty = self.to_odom(d['frame'])
            for k in ('carrot', 'goal'):
                if d.get(k):
                    x, y = d[k]
                    d[k] = [round(c * x - s * y + tx, 2), round(s * x + c * y + ty, 2)]
            if d.get('pose'):
                x, y, a = d['pose']
                d['pose'] = [round(c * x - s * y + tx, 3), round(s * x + c * y + ty, 3), round(a + math.atan2(s, c), 4)]
        self.jl('candidates.jsonl', d)

    def on_mppi(self, msg):
        now = self.now()
        if now - self.last_mppi < 0.19 or not msg.markers:
            return
        self.last_mppi = now
        cand, opt, frame = [], [], None
        for m in msg.markers:
            frame = frame or m.header.frame_id
            pts = [(p.x, p.y) for p in m.points] if m.points else [(m.pose.position.x, m.pose.position.y)]
            (opt if 'Optimal' in m.ns else cand).extend(pts)
        c, s, tx, ty = self.to_odom(frame)
        step = max(1, len(cand) // 800)

        def odom(pts):
            return [[round(c * x - s * y + tx, 2), round(s * x + c * y + ty, 2)] for x, y in pts]
        self.jl('mppi.jsonl', {'t': round(now, 3), 'cand': odom(cand[::step]), 'opt': odom(opt)})

    # ------------------------------------------------------------------ state
    def on_odom(self, msg):
        self.st['v'] = [round(msg.twist.twist.linear.x, 3), round(msg.twist.twist.angular.z, 3)]

    def on_imu(self, msg):
        self.count('imu')
        q = msg.orientation
        roll = math.atan2(2 * (q.w * q.x + q.y * q.z), 1 - 2 * (q.x * q.x + q.y * q.y))
        pitch = math.asin(max(-1.0, min(1.0, 2 * (q.w * q.y - q.z * q.x))))
        self.st['imu'] = [round(msg.angular_velocity.z, 4), round(math.degrees(roll), 1), round(math.degrees(pitch), 1)]

    def on_nav_state(self, msg):
        self.count('nav')
        try:
            d = json.loads(msg.data)
        except ValueError:
            return
        prev = self.st.get('navs')
        self.st['navs'] = d
        if prev is None or prev.get('mode') != d.get('mode'):
            self.event('nav_mode', mode=d.get('mode'), why=d.get('why'))

    def on_safety(self, msg):
        self.st['safety'] = msg.data
        if msg.data != self.last_safety:
            self.event('safety', state=msg.data)
            self.last_safety = msg.data

    def on_feedback(self, msg):
        f = msg.feedback
        self.st['nav'] = {'to_go': round(f.distance_remaining, 2), 'recov': f.number_of_recoveries,
                          'nav_t': round(f.navigation_time.sec + 1e-9 * f.navigation_time.nanosec, 1)}

    def on_status(self, msg):
        for s in msg.status_list:
            gid = bytes(s.goal_info.goal_id.uuid).hex()[:8]
            if self.goal_status.get(gid) != s.status:
                self.goal_status[gid] = s.status
                self.event('nav_goal', id=gid, status=STATUS.get(s.status, str(s.status)))
                self.st['nav_status'] = STATUS.get(s.status, str(s.status))

    def telemetry(self):
        row = {'t': round(self.now(), 3), 'pose': self.pose()}
        row.update(self.st)
        self.jl('telemetry.jsonl', row)


def main():
    rclpy.init()
    node = RunRecorder()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.event('stop', frames=node.n_frames, dropped=node.n_drop)
        time.sleep(0.5)
        for f in node.files.values():
            f.flush()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
