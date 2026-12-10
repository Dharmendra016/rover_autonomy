#!/usr/bin/env python3
"""
Live top-down video of a simulation run (or a real run: no truth layer then), MP4.

    python3 sim_video.py OUT.mp4 [--goal X Y] [--fps 5] [--span 12]

Left: world, map frame, centred on the rover (`span` m wide)
  dark grey   unknown                 light grey  seen free (camera fan memory)
  pale blue   driven (body memory)    red         obstacle in the drivability map
  white       TRUE obstacles (sim)    yellow ring phantom (sim: reported but not there)
  cyan        camera free-space fan   blue line   global path (planner_server)
  green arrow chosen direction        orange dot  carrot   orange star goal
  rover: true footprint (blue), trail (thin blue)
Right: what the navigator decides and why, commands through the chain, governor, safety.
"""
import argparse
import json
import math
import os
import signal
import time

import cv2
import numpy as np
import rclpy
from geometry_msgs.msg import PolygonStamped, Twist
from nav_msgs.msg import OccupancyGrid, Odometry, Path
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import Float32MultiArray, String
from tf2_ros import Buffer, TransformListener
from visualization_msgs.msg import MarkerArray

BE = QoSProfile(depth=2, reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST)
LIMITER = {0: 'none', 1: 'free space', 2: 'people', 3: 'stale map', 4: 'goal approach'}


def yaw_of(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


class SimVideo(Node):
    def __init__(self, a):
        super().__init__('sim_video')
        self.a = a
        self.S = 720
        self.span = a.span
        self.ppm = self.S / self.span
        self.vw = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*'mp4v'), a.fps, (self.S + 420, self.S))
        self.st = {}
        self.mem = None
        self.markers = {}
        self.trail = []
        self.t0 = time.time()
        self.n = 0
        self.tf = Buffer()
        self.tfl = TransformListener(self.tf, self)
        sub = self.create_subscription
        sub(OccupancyGrid, '/local_map/memory', lambda m: setattr(self, 'mem', m), BE)
        sub(OccupancyGrid, '/local_map', lambda m: self.st.__setitem__('map', m), BE)
        sub(Odometry, '/sim/truth', lambda m: self.st.__setitem__('truth', m), 10)
        sub(Odometry, '/odometry/filtered', lambda m: self.st.__setitem__('odom', m), BE)
        sub(Path, '/plan', lambda m: self.st.__setitem__('plan', m), 5)
        sub(Path, '/navigator/path', lambda m: self.st.__setitem__('npath', m), 5)
        sub(PolygonStamped, '/perception/freespace', lambda m: self.st.__setitem__('fan', m), BE)
        sub(MarkerArray, '/sim/markers', self.on_world, 2)
        sub(MarkerArray, '/navigator/arrow', lambda m: self.st.__setitem__('arrow', m), 2)
        sub(String, '/navigator/state', self.on_nav, 10)
        sub(String, '/safety/state', lambda m: self.st.__setitem__('safety', m.data), 10)
        sub(Float32MultiArray, '/governor/state', lambda m: self.st.__setitem__('gov', list(m.data)), 10)
        for topic, key in (('/cmd_vel_nav', 'nav'), ('/cmd_vel_safe', 'gov_out'), ('/cmd_vel', 'cmd')):
            sub(Twist, topic, lambda m, k=key: self.st.__setitem__(k, (m.linear.x, m.angular.z)), 10)
        self.create_timer(1.0 / a.fps, self.frame)

    def on_world(self, msg):
        self.markers = {(m.ns, m.id): m for m in msg.markers}

    def on_nav(self, msg):
        try:
            self.st['navs'] = json.loads(msg.data)
        except ValueError:
            pass

    def T(self, target, source):
        try:
            tf = self.tf.lookup_transform(target, source, rclpy.time.Time())
        except Exception:  # noqa: BLE001
            return None
        t = tf.transform.translation
        return t.x, t.y, yaw_of(tf.transform.rotation)

    @staticmethod
    def apply(T, xy):
        c, s = math.cos(T[2]), math.sin(T[2])
        xy = np.asarray(xy, float).reshape(-1, 2)
        return np.c_[T[0] + c * xy[:, 0] - s * xy[:, 1], T[1] + s * xy[:, 0] + c * xy[:, 1]]

    def px(self, xy, centre):
        xy = np.asarray(xy, float).reshape(-1, 2)
        u = (xy[:, 0] - centre[0]) * self.ppm + self.S / 2
        v = self.S / 2 - (xy[:, 1] - centre[1]) * self.ppm
        return np.c_[u, v].astype(np.int32)

    def frame(self):
        S = self.S
        img = np.full((S, S, 3), 45, np.uint8)
        truth = self.st.get('truth')
        rover = None
        if truth is not None:
            p = truth.pose.pose
            rover = (p.position.x, p.position.y, yaw_of(p.orientation))
        else:
            Tb = self.T('map', 'base_footprint')
            rover = Tb
        if rover is None:
            return
        centre = rover[:2]
        T_mo = self.T('map', 'odom') or (0.0, 0.0, 0.0)
        # drivability memory (odom grid -> map, drawn by warping)
        g = self.mem if self.mem is not None else self.st.get('map')
        if g is not None:
            d = np.frombuffer(g.data, np.int8).reshape(g.info.height, g.info.width)
            col = np.zeros(d.shape + (3,), np.uint8)
            col[:] = (45, 45, 45)
            if self.mem is not None:
                col[d == 30] = (150, 150, 150)
                col[d == 60] = (200, 170, 120)
            else:
                col[d == 0] = (150, 150, 150)
            col[d == 100] = (40, 40, 210)
            col = col[::-1]                                  # row 0 = top = max y
            res, ox, oy = g.info.resolution, g.info.origin.position.x, g.info.origin.position.y
            Hh = d.shape[0]
            # pixel (c, r) of col -> odom (ox + (c+.5) res, oy + (Hh - r - .5) res) -> map -> image px
            c, s = math.cos(T_mo[2]), math.sin(T_mo[2])
            k = self.ppm * res
            # image u = (mx - cx) ppm + S/2, v = S/2 - (my - cy) ppm
            o_m = self.apply(T_mo, [(ox, oy + Hh * res)])[0]
            u0 = (o_m[0] - centre[0]) * self.ppm + S / 2
            v0 = S / 2 - (o_m[1] - centre[1]) * self.ppm
            M = np.array([[c * k, s * k, u0], [-s * k, c * k, v0]], np.float32)
            img = cv2.warpAffine(col, M, (S, S), flags=cv2.INTER_NEAREST, borderValue=(45, 45, 45))
        # grid lines every metre
        for gx in range(int(centre[0] - self.span), int(centre[0] + self.span) + 1):
            u = int((gx - centre[0]) * self.ppm + S / 2)
            cv2.line(img, (u, 0), (u, S), (60, 60, 60), 1)
        for gy in range(int(centre[1] - self.span), int(centre[1] + self.span) + 1):
            v = int(S / 2 - (gy - centre[1]) * self.ppm)
            cv2.line(img, (0, v), (S, v), (60, 60, 60), 1)
        # truth world
        for (ns, _), m in self.markers.items():
            q = m.pose.orientation
            yaw = yaw_of(q)
            if m.type == 1:     # CUBE
                hx, hy = m.scale.x / 2, m.scale.y / 2
                pts = self.apply((m.pose.position.x, m.pose.position.y, yaw),
                                 [(hx, hy), (-hx, hy), (-hx, -hy), (hx, -hy)])
                cv2.polylines(img, [self.px(pts, centre)], True, (255, 255, 255), 2)
            elif m.type == 3:   # CYLINDER
                cc = self.px([(m.pose.position.x, m.pose.position.y)], centre)[0]
                col = (0, 220, 255) if ns == 'phantoms' else (255, 0, 255) if ns == 'people' else (255, 255, 255)
                cv2.circle(img, tuple(int(v) for v in cc), max(2, int(m.scale.x / 2 * self.ppm)), col, 2)
        # free-space fan (base frame at its stamp ~ current pose)
        fan = self.st.get('fan')
        if fan is not None and len(fan.polygon.points) > 2:
            Tf = self.T('map', 'base_footprint') or rover
            pts = self.apply(Tf, [(pp.x, pp.y) for pp in fan.polygon.points])
            cv2.polylines(img, [self.px(pts, centre)], True, (255, 220, 0), 1)
        # path
        for key, col, th in (('plan', (160, 110, 70), 1), ('npath', (255, 120, 30), 2)):
            plan = self.st.get(key)
            if plan is not None and len(plan.poses) > 1:
                Tp = self.T('map', plan.header.frame_id or 'map') or (0, 0, 0)
                pts = self.apply(Tp, [(ps.pose.position.x, ps.pose.position.y) for ps in plan.poses])
                cv2.polylines(img, [self.px(pts, centre)], False, col, th)
        # trail + rover
        if not self.trail or math.hypot(rover[0] - self.trail[-1][0], rover[1] - self.trail[-1][1]) > 0.05:
            self.trail.append(rover[:2])
        if len(self.trail) > 1:
            cv2.polylines(img, [self.px(self.trail, centre)], False, (255, 160, 90), 1)
        fp = self.apply(rover, [(0.44, 0.36), (-0.44, 0.36), (-0.44, -0.36), (0.44, -0.36)])
        cv2.fillPoly(img, [self.px(fp, centre)], (200, 90, 20))
        nose = self.apply(rover, [(0.0, 0.0), (0.5, 0.0)])
        cv2.line(img, *[tuple(int(v) for v in p_) for p_ in self.px(nose, centre)], (255, 255, 255), 2)
        # navigator arrow + carrot (odom frame)
        arr = self.st.get('arrow')
        if arr is not None:
            for m in arr.markers:
                if m.ns == 'direction' and len(m.points) == 2:
                    pts = self.apply(T_mo, [(m.points[0].x, m.points[0].y), (m.points[1].x, m.points[1].y)])
                    a_, b_ = self.px(pts, centre)
                    cv2.arrowedLine(img, tuple(int(v) for v in a_), tuple(int(v) for v in b_), (60, 255, 60), 4,
                                    tipLength=0.25)
                elif m.ns == 'carrot':
                    cc = self.px(self.apply(T_mo, [(m.pose.position.x, m.pose.position.y)]), centre)[0]
                    cv2.circle(img, tuple(int(v) for v in cc), 7, (0, 150, 255), -1)
        if self.a.goal:
            gg = self.px([self.a.goal], centre)[0]
            cv2.drawMarker(img, tuple(int(v) for v in gg), (0, 165, 255), cv2.MARKER_STAR, 26, 3)
        cv2.putText(img, '1 m grid', (10, S - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)
        # HUD
        hud = np.full((S, 420, 3), 25, np.uint8)
        y = [30]

        def put(text, col=(230, 230, 230), sc=0.6, th=1):
            cv2.putText(hud, text, (12, y[0]), cv2.FONT_HERSHEY_SIMPLEX, sc, col, th)
            y[0] += int(30 * sc / 0.6)
        t = time.time() - self.t0
        put(f'{self.a.title}   t = {t:5.1f} s', (255, 255, 255), 0.65, 2)
        nv = self.st.get('navs', {})
        mode = nv.get('mode', '-')
        mcol = {'DRIVE': (80, 255, 80), 'TURN': (0, 220, 255), 'BACKUP': (255, 160, 60), 'WAIT': (60, 60, 255)}.get(mode, (230, 230, 230))
        put(f'MODE  {mode}', mcol, 0.9, 2)
        put(f'{nv.get("why", "")}', mcol, 0.55)
        y[0] += 6
        put(f'goal dist {nv.get("d_goal", "-")} m   carrot bearing {nv.get("alpha", "-")} deg')
        put(f'chosen direction {nv.get("h", "-")} deg  free {nv.get("f", "-")} m (known {nv.get("fk", "-")})')
        put(f'spot turn room  left {nv.get("spin_l", "-")}  right {nv.get("spin_r", "-")} deg')
        put(f'arc curvature {nv.get("kappa", "-")}  known-free along arc {nv.get("s_free", "-")} m')
        put(f'recoveries (back-ups) {nv.get("recoveries", 0)}')
        y[0] += 10
        for key, name in (('nav', 'navigator'), ('gov_out', 'after governor'), ('cmd', 'to motors')):
            v = self.st.get(key)
            put(f'{name:15s} v {v[0]:+.2f} m/s  w {v[1]:+.2f} rad/s' if v else f'{name:15s} -')
        if truth is not None:
            put(f'{"actual (truth)":15s} v {truth.twist.twist.linear.x:+.2f} m/s  w {truth.twist.twist.angular.z:+.2f} rad/s',
                (255, 200, 120))
        gov = self.st.get('gov')
        if gov:
            put(f'governor: known-free {gov[0]:.2f} m, v_safe {gov[1]:.2f}, limit: {LIMITER.get(int(gov[5]), gov[5])}')
        put(f'safety: {self.st.get("safety", "-")}')
        if truth is not None:
            put(f'collisions {int(truth.twist.twist.linear.z)}   min clearance {truth.twist.twist.linear.y:.2f} m',
                (120, 120, 255) if truth.twist.twist.linear.z else (230, 230, 230))
        y[0] = S - 150
        for text, col in (('legend', (255, 255, 255)), ('red: obstacle in map   white: true obstacle', (230, 230, 230)),
                          ('light grey: seen free   blue-grey: driven', (230, 230, 230)),
                          ('cyan: camera free-space fan', (255, 220, 0)), ('blue: path followed (thin: latest plan)', (255, 160, 60)), ('orange dot: carrot  star: goal', (0, 165, 255)),
                          ('green arrow: chosen direction', (60, 255, 60))):
            put(text, col, 0.5)
        self.vw.write(np.hstack([img, hud]))
        self.n += 1

    def close(self):
        self.vw.release()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out')
    ap.add_argument('--goal', nargs=2, type=float)
    ap.add_argument('--fps', type=float, default=5.0)
    ap.add_argument('--span', type=float, default=12.0)
    ap.add_argument('--title', default='')
    a = ap.parse_args()
    a.title = a.title or os.path.splitext(os.path.basename(a.out))[0]
    rclpy.init()
    node = SimVideo(a)
    stop = [False]
    signal.signal(signal.SIGTERM, lambda *_: stop.__setitem__(0, True))
    signal.signal(signal.SIGINT, lambda *_: stop.__setitem__(0, True))
    while not stop[0] and rclpy.ok():
        rclpy.spin_once(node, timeout_sec=0.05)
    node.close()
    print(f'video {a.out}: {node.n} frames')


if __name__ == '__main__':
    main()
