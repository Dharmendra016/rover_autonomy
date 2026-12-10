#!/usr/bin/env python3
"""
Adapted from vineyard_rover_algorithm (speed_governor.py) for the PVC rover (2026-12-03):
footprint 0.86 x 0.71 m (34 x 28 in, measured), camera latency ~0.45 s + control, depth trusted to ~4 m, top speed
~0.45 m/s (motors: PWM = 90 + 285 v, capped at 220). Chain: velocity_smoother -> governor
(/cmd_vel_smoothed -> /cmd_vel_safe) -> safety_gate -> esp32_bridge.

SUPER's safety idea for a ground rover: ALWAYS keep a backup trajectory inside KNOWN-FREE space.

A drone's backup is a separate path to a hover point. A ground rover's backup is simply
"brake along the path it is following". So, every command:

  1. sweep the rover's front edge along the planned path (/plan) while the rover is tracking it,
     otherwise along the commanded arc (curvature w/v), through /local_map
  2. s_free = distance until the swept edge touches a cell that is OCCUPIED or UNKNOWN
     (unknown != free; exception: the camera's blind zone right in front of the bumper,
     see `near_zone`)
  3. v_safe = a * (-t + sqrt(t^2 + 2 (s_free - margin) / a))
     = the highest speed from which reaction latency t plus braking at a still stops
     `margin` before the first not-known-free cell        (plan Section 9.5)
  4. people in the lane ahead: slow down / yield
  5. output v = min(v_cmd, v_safe, v_people); w scaled to keep the same curvature (same path)

The camera's trusted range sets the top speed. PVC rover: a = 0.8 m/s^2, t = 0.6 s, margin 0.25 m
-> 0.45 m/s needs ~0.65 m of known-free space ahead of the bumper; 4.5 m/s would need ~11 m.

/cmd_vel_smoothed -> [governor] -> /cmd_vel_gov
State: /governor/state Float32MultiArray [s_free, v_safe, v_people, v_in, v_out, limiter]
       limiter: 0 none, 1 free space, 2 people, 3 stale map, 4 approaching the goal
"""
import math

import cv2
import numpy as np
import rclpy
from geometry_msgs.msg import Point, PoseArray, Twist
from nav_msgs.msg import OccupancyGrid, Path
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import ColorRGBA, Float32MultiArray
from tf2_ros import Buffer, TransformListener
from visualization_msgs.msg import Marker

QOS = QoSProfile(depth=2, reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST)


def shadow_mask(data, res, shadow=0.35):
    """UNKNOWN cells within `shadow` m of an occupied cell (bool mask). A monocular camera sees
    only the faces turned toward it; the rest of a box is unknown and the body swung into such
    unseen sides in the simulator (clutter, 2026-12-04)."""
    occ = (data >= 50).astype(np.uint8)
    if not occ.any():
        return np.zeros(data.shape, bool)
    r = max(1, int(round(shadow / res)))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    return cv2.dilate(occ, k).astype(bool) & (data < 0)


SHADOW_KEEP_OUT = 1.0   # m: no shadows this close to the rover. The floor just in front of the
#                         bumper is always unknown (camera blind zone); shadows of a wall / pliers
#                         spread into it, so the rover was "touching" everything and never moved
#                         (real rover 2026-12-04). Up close the real obstacle points count.


def body_grid(data, origin, res, shadow, xy, keep_out=SHADOW_KEEP_OUT):
    """Grid for footprint checks: the map + obstacle shadows farther than keep_out from xy."""
    if shadow is None or not shadow.any():
        return data
    H, W = data.shape
    cx = origin[0] + (np.arange(W) + 0.5) * res
    cy = origin[1] + (np.arange(H) + 0.5) * res
    far = (cx[None, :] - xy[0]) ** 2 + (cy[:, None] - xy[1]) ** 2 > keep_out ** 2
    out = data.copy()
    out[shadow & far] = 100
    return out


def yaw_of(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


class SpeedGovernor(Node):
    def __init__(self):
        super().__init__('speed_governor')
        p = self.declare_parameter
        p('a_brake', 0.8)            # m/s^2 assumed braking (wet grass: lower it)
        p('t_latency', 0.6)         # s perception + map + control latency
        p('margin', 0.25)             # m to keep before the first not-known-free cell
        p('horizon', 5.0)           # m swept along the arc
        p('front_offset', 0.44)      # m base centre -> front bumper
        p('half_width', 0.40)        # m half width of the swept edge (0.356 rover + 4 cm; 0.43 blocked 1 m gaps)
        p('near_zone', 1.0)          # m ahead of base: below the camera's view; unknown here
                                     #   counts as free unless marked occupied (it was seen
                                     #   before it entered the blind zone)
        p('v_max', 0.5)
        p('v_min_move', 0.03)        # below the smoother's first acceleration step (0.075 m/s),
                                     # otherwise a creep from standstill is never let through
        p('people_stop_dist', 1.0)
        p('people_slow_dist', 2.5)
        p('people_slow_speed', 0.2)
        p('people_halfwidth', 0.8)   # lateral corridor in which a person counts as "in the lane"
        p('map_timeout', 0.6)
        p('v_reverse', 0.15)          # max reversing speed (no rear camera)
        p('reverse_unknown', 0.25)    # m of unknown ground a reverse may cross (same rule as the navigator)
        p('track_err', 0.05)         # m, extra half width when braking along the plan
        p('prox_margin', 0.15)       # m, wider corridor for the proximity speed limit
        p('v_tight', 0.25)            # m/s, max speed through tight passages
        p('a_goal', 0.5)             # m/s^2, comfortable deceleration to the goal
        p('body_horizon', 1.0)       # m, whole-footprint check along the first part of the path
        p('body_pad', 0.05)          # m, padding of that footprint
        p('half_length', 0.44)       # m
        p('turn_radius', 0.65)       # circumscribed radius of the footprint + 0.1 m
        p('w_spot', 0.43)            # rad/s, max spot-turn rate when the commanded arc is blocked
                                     # (the skid steer does ~0.3 rad/s at most on the spot, skid_drive.py)
        p('spot_pad', 0.03)          # m, footprint padding for the spot-turn check
        p('half_body_width', 0.36)    # m, rover half width (outline for body / spot-turn checks)
        p('base_frame', 'base_footprint')
        gp = lambda n: self.get_parameter(n).value  # noqa: E731
        self.a, self.tl, self.m = gp('a_brake'), gp('t_latency'), gp('margin')
        self.horizon, self.front = gp('horizon'), gp('front_offset')
        self.hw, self.near = gp('half_width'), gp('near_zone')
        self.reverse_unknown = gp('reverse_unknown')
        self.vmax, self.vmin = gp('v_max'), gp('v_min_move')
        self.p_stop, self.p_slow = gp('people_stop_dist'), gp('people_slow_dist')
        self.p_v, self.p_hw = gp('people_slow_speed'), gp('people_halfwidth')
        self.map_timeout = gp('map_timeout')
        self.v_reverse, self.r_circ = gp('v_reverse'), gp('turn_radius')
        self.track_err, self.prox_margin = gp('track_err'), gp('prox_margin')
        self.v_tight = gp('v_tight')
        self.a_goal = gp('a_goal')
        self.w_spot = gp('w_spot')
        self.half_body = gp('half_body_width')
        self.body_horizon = gp('body_horizon')
        def outline(pad):
            hl, hwb = gp('half_length') + pad, gp('half_body_width') + pad
            n_l, n_w = int(2 * hl / 0.08) + 1, int(2 * hwb / 0.08) + 1
            xs, ys = np.linspace(-hl, hl, n_l), np.linspace(-hwb, hwb, n_w)
            return np.vstack([np.c_[xs, np.full(n_l, hwb)], np.c_[xs, np.full(n_l, -hwb)],
                              np.c_[np.full(n_w, hl), ys], np.c_[np.full(n_w, -hl), ys]])
        self.outline_pad = outline(gp('body_pad'))
        self.outline_bare = outline(0.02)    # used only while already touching the padding
        self.outline = self.outline_pad
        # spot turns are slow (corners move at <= 0.75 m/s) and drift < 5 cm: a smaller pad lets
        # the rover turn round in a 2 m lane (half diagonal 0.76 m vs ~0.95 m to the canopy)
        self.outline_spot_pad = outline(gp('spot_pad'))
        self.outline_spot = self.outline_spot_pad
        self.base = gp('base_frame')

        self.grid = None                 # (data int8 HxW, origin xy, res, frame, t_recv)
        self.body_data = None            # data + obstacle shadows, for footprint checks
        self.shadow = None
        self.people = []                 # list of (t, x_odom, y_odom)
        self.tf_buf = Buffer()
        self.tf_l = TransformListener(self.tf_buf, self)
        # offsets across the front edge
        self.lat = np.linspace(-self.hw, self.hw, max(3, int(2 * self.hw / 0.1) + 1))
        self.s = np.arange(0.0, self.horizon + 1e-6, 0.1)

        self.create_subscription(OccupancyGrid, '/local_map', self.on_map, QOS)
        self.create_subscription(PoseArray, '/perception/people', self.on_people, QOS)
        self.path = None                 # (xy Nx2 in the path frame, frame, t_recv)
        self.create_subscription(Path, '/plan', self.on_path, 5)
        self.create_subscription(Twist, 'cmd_vel_smoothed', self.on_cmd, 10)
        # 2026-12-09 steering check: on the power bank the rover often cannot turn at all (PWM 230 on the
        # spot -> 0 deg, then brownout). An arc meant to steer AROUND an obstacle then drives STRAIGHT
        # into it (helmet, wall, car). If the gyro shows the commanded turn is not happening, forward
        # motion on turning commands is stopped until it does.
        self.declare_parameter('steer_check', True)
        self.steer_check = bool(self.get_parameter('steer_check').value)
        self.gyro, self.gyro_t = 0.0, -1.0
        self.steer_bad_since, self.steer_block_until = None, 0.0
        self.create_subscription(Float32MultiArray, '/rover/drive_state', self.on_drive_state, 10)
        self.create_timer(0.1, self.watchdog)
        self.pub = self.create_publisher(Twist, 'cmd_vel_gov', 10)
        self.t_cmd = None
        self.state_pub = self.create_publisher(Float32MultiArray, '/governor/state', 10)
        self.marker_pub = self.create_publisher(Marker, '/governor/arc', 5)
        v3 = self.v_safe(3.0)
        self.get_logger().info(f'speed governor: a={self.a} t={self.tl} margin={self.m} -> '
                               f'3 m known-free allows {v3:.2f} m/s (capped at {self.vmax})')

    def arc(self, kappa, direction=1.0):
        s = self.s[:int(self.body_horizon / 0.1) + 1] * direction
        if abs(kappa) < 1e-4:
            return s, np.zeros_like(s), np.zeros_like(s)
        th = kappa * s
        return np.sin(th) / kappa, (1 - np.cos(th)) / kappa, th

    def v_safe(self, s_free):
        d = max(0.0, s_free - self.m)
        return self.a * (-self.tl + math.sqrt(self.tl ** 2 + 2.0 * d / self.a))

    # ------------------------------------------------------------------ inputs
    def on_map(self, msg):
        data = np.frombuffer(msg.data, np.int8).reshape(msg.info.height, msg.info.width)
        self.grid = (data, np.array([msg.info.origin.position.x, msg.info.origin.position.y]),
                     msg.info.resolution, msg.header.frame_id,
                     self.get_clock().now().nanoseconds * 1e-9)
        self.shadow = shadow_mask(data, msg.info.resolution)
        self.body_data = data

    def on_people(self, msg):
        if self.grid is None:
            return
        T = self.pose(self.grid[3], rclpy.time.Time.from_msg(msg.header.stamp))
        now = self.get_clock().now().nanoseconds * 1e-9
        self.people = [p for p in self.people if now - p[0] < 1.0]
        if T is None:
            return
        x0, y0, yaw = T
        c, s = math.cos(yaw), math.sin(yaw)
        for ps in msg.poses:
            px, py = ps.position.x, ps.position.y
            self.people.append((now, x0 + c * px - s * py, y0 + s * px + c * py))

    def on_path(self, msg):
        if len(msg.poses) < 2:
            self.path = None
            return
        xy = np.array([[p.pose.position.x, p.pose.position.y] for p in msg.poses])
        self.path = (xy, msg.header.frame_id, self.get_clock().now().nanoseconds * 1e-9)

    def path_remaining(self):
        """Distance along the plan from the rover to its end (the next goal), or None."""
        if self.path is None or self.get_clock().now().nanoseconds * 1e-9 - self.path[2] > 3.0:
            return None
        xy, frame, _ = self.path
        T = self.pose(frame)
        if T is None:
            return None
        i0 = int(np.argmin(np.hypot(xy[:, 0] - T[0], xy[:, 1] - T[1])))
        rest = xy[i0:]
        return float(np.hypot(rest[0, 0] - T[0], rest[0, 1] - T[1]) +
                     np.sum(np.hypot(np.diff(rest[:, 0]), np.diff(rest[:, 1]))))

    def path_in_base(self, pose_odom):
        """Planned path ahead of the rover, resampled every 0.1 m, in the base frame, or None if
        the rover is not tracking it (then the commanded arc is the honest backup)."""
        if self.path is None or self.get_clock().now().nanoseconds * 1e-9 - self.path[2] > 3.0:
            return None
        xy, frame, _ = self.path
        T = self.pose(frame)               # base pose in the path frame
        if T is None:
            return None
        x0, y0, yaw0 = T
        c, s = math.cos(yaw0), math.sin(yaw0)
        d = xy - [x0, y0]
        bx, by = c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]
        i0 = int(np.argmin(np.hypot(bx, by)))
        if np.hypot(bx[i0], by[i0]) > 0.5:
            return None
        bx, by = bx[i0:], by[i0:]
        seg = np.hypot(np.diff(bx), np.diff(by))
        s_acc = np.concatenate([[0.0], np.cumsum(seg)])
        if s_acc[-1] < 0.5:
            return None
        s_new = np.arange(0.0, min(self.horizon, s_acc[-1]) + 1e-6, 0.1)
        px, py = np.interp(s_new, s_acc, bx), np.interp(s_new, s_acc, by)
        th = np.arctan2(np.gradient(py), np.gradient(px))
        if abs(th[0]) > math.radians(35):
            return None
        return px, py, th

    def sweep(self, bx, by, th, pose, edge, near, hw=None):
        """First distance along (bx, by, th) [base frame] at which the leading edge (half width
        hw) touches a cell that is occupied, or unknown outside the near zone."""
        data, origin, res, _, _ = self.grid
        x0, y0, yaw0 = pose
        hw = self.hw if hw is None else hw
        lat = np.linspace(-hw, hw, max(3, int(2 * hw / 0.1) + 1))
        fx = bx[:, None] + np.cos(th)[:, None] * edge - np.sin(th)[:, None] * lat[None]
        fy = by[:, None] + np.sin(th)[:, None] * edge + np.cos(th)[:, None] * lat[None]
        c, sn = math.cos(yaw0), math.sin(yaw0)
        wx, wy = x0 + c * fx - sn * fy, y0 + sn * fx + c * fy
        ix = np.floor((wx - origin[0]) / res).astype(int)
        iy = np.floor((wy - origin[1]) / res).astype(int)
        H, W = data.shape
        inside = (ix >= 0) & (ix < W) & (iy >= 0) & (iy < H)
        val = np.full(ix.shape, -1, np.int16)
        val[inside] = data[iy[inside], ix[inside]]
        s = np.arange(len(bx)) * 0.1
        ahead = (s + abs(edge))[:, None]
        blocked = (val >= 50) | ((val < 0) & (ahead > near))
        rows = np.flatnonzero(blocked.any(axis=1))
        return float(s[rows[0]]) if len(rows) else float(s[-1])

    def pose(self, frame, stamp=None):
        try:
            tf = self.tf_buf.lookup_transform(frame, self.base, stamp or rclpy.time.Time())
        except Exception:  # noqa: BLE001
            try:
                tf = self.tf_buf.lookup_transform(frame, self.base, rclpy.time.Time())
            except Exception:  # noqa: BLE001
                return None
        t = tf.transform.translation
        return t.x, t.y, yaw_of(tf.transform.rotation)

    # ------------------------------------------------------------------ core
    def free_distance(self, kappa, pose, direction=1.0):
        """Known-free distance for the leading edge (front, or rear when reversing)."""
        data, origin, res, _, _ = self.grid
        x0, y0, yaw0 = pose
        s = self.s * direction
        if abs(kappa) < 1e-4:
            bx, by, th = s, np.zeros_like(s), np.zeros_like(s)
        else:
            th = kappa * s
            bx, by = np.sin(th) / kappa, (1 - np.cos(th)) / kappa
        edge = self.front * direction
        # leading-edge sample points in the base frame at each s
        fx = bx[:, None] + np.cos(th)[:, None] * edge - np.sin(th)[:, None] * self.lat[None]
        fy = by[:, None] + np.sin(th)[:, None] * edge + np.cos(th)[:, None] * self.lat[None]
        c, sn = math.cos(yaw0), math.sin(yaw0)
        wx, wy = x0 + c * fx - sn * fy, y0 + sn * fx + c * fy
        ix = np.floor((wx - origin[0]) / res).astype(int)
        iy = np.floor((wy - origin[1]) / res).astype(int)
        H, W = data.shape
        inside = (ix >= 0) & (ix < W) & (iy >= 0) & (iy < H)
        val = np.full(ix.shape, -1, np.int16)
        val[inside] = data[iy[inside], ix[inside]]
        if direction > 0:
            ahead, near = (self.s + self.front)[:, None], self.near
        else:
            # reversing (no rear camera): driven / seen-free ground, plus up to reverse_unknown m
            # of unknown; obstacles never. Same rule as pvc_navigator (2026-12-04: the old
            # "driven only, whole width" refused every back-up after a spot turn)
            ahead, near = self.s[:, None], self.reverse_unknown
        blocked = (val >= 50) | ((val < 0) & (ahead > near))
        rows = np.flatnonzero(blocked.any(axis=1))
        s_free = float(self.s[rows[0]]) if len(rows) else float(self.horizon)
        return s_free, bx, by, th

    def body_sweep(self, bx, by, th, pose):
        """First distance along the path at which the WHOLE footprint outline (sides and rear
        included, + body_pad) touches an occupied cell. Only the first `body_horizon` metres:
        this catches the sides swinging into an obstacle that is already beside the rover,
        which the leading-edge sweep cannot see."""
        _, origin, res, _, _ = self.grid
        data = self.body_data
        x0, y0, yaw0 = pose
        k = min(len(bx), int(self.body_horizon / 0.1) + 1)
        ol = self.outline                                    # (M, 2) in the base frame
        c, s = np.cos(th[:k])[:, None], np.sin(th[:k])[:, None]
        fx = bx[:k, None] + c * ol[None, :, 0] - s * ol[None, :, 1]
        fy = by[:k, None] + s * ol[None, :, 0] + c * ol[None, :, 1]
        cw, sw = math.cos(yaw0), math.sin(yaw0)
        wx, wy = x0 + cw * fx - sw * fy, y0 + sw * fx + cw * fy
        ix = np.floor((wx - origin[0]) / res).astype(int)
        iy = np.floor((wy - origin[1]) / res).astype(int)
        H, W = data.shape
        inside = (ix >= 0) & (ix < W) & (iy >= 0) & (iy < H)
        val = np.zeros(ix.shape, np.int16)
        val[inside] = data[iy[inside], ix[inside]]
        rows = np.flatnonzero((val >= 50).any(axis=1))
        return float(rows[0] * 0.1) if len(rows) else float('inf')

    def spot_turn_blocked(self, pose, w, horizon=1.5):
        """Would the padded footprint touch an occupied cell while rotating in place at w for
        `horizon` seconds? (exact outline at 5-degree steps - not the conservative circle)"""
        ang = np.arange(0.0, abs(w) * horizon + 1e-6, math.radians(5.0)) * math.copysign(1.0, w)
        if len(ang) == 0:
            ang = np.array([0.0])
        zeros = np.zeros_like(ang)
        return self.body_sweep_at(zeros, zeros, ang, pose, self.outline_spot)

    def body_sweep_at(self, bx, by, th, pose, ol=None):
        _, origin, res, _, _ = self.grid
        data = self.body_data
        x0, y0, yaw0 = pose
        ol = self.outline if ol is None else ol
        c, s = np.cos(th)[:, None], np.sin(th)[:, None]
        fx = bx[:, None] + c * ol[None, :, 0] - s * ol[None, :, 1]
        fy = by[:, None] + s * ol[None, :, 0] + c * ol[None, :, 1]
        cw, sw = math.cos(yaw0), math.sin(yaw0)
        ix = np.floor((x0 + cw * fx - sw * fy - origin[0]) / res).astype(int)
        iy = np.floor((y0 + sw * fx + cw * fy - origin[1]) / res).astype(int)
        H, W = data.shape
        inside = (ix >= 0) & (ix < W) & (iy >= 0) & (iy < H)
        return bool(np.any(data[iy[inside], ix[inside]] >= 50))

    def occupied_near(self, pose, radius):
        """Any occupied cell within `radius` of the base centre (turning on the spot sweeps
        the circumscribed circle of the footprint)."""
        _, origin, res, _, _ = self.grid
        data = self.body_data
        x0, y0, _ = pose
        n = int(np.ceil(radius / res))
        cx, cy = int((x0 - origin[0]) / res), int((y0 - origin[1]) / res)
        H, W = data.shape
        y_lo, y_hi, x_lo, x_hi = max(0, cy - n), min(H, cy + n + 1), max(0, cx - n), min(W, cx + n + 1)
        if y_lo >= y_hi or x_lo >= x_hi:
            return False
        win = data[y_lo:y_hi, x_lo:x_hi]
        yy, xx = np.mgrid[y_lo:y_hi, x_lo:x_hi]
        d = np.hypot((xx + 0.5) * res + origin[0] - x0, (yy + 0.5) * res + origin[1] - y0)
        return bool(np.any((win >= 50) & (d < radius)))

    def people_limit(self, pose):
        if not self.people:
            return self.vmax, None
        x0, y0, yaw0 = pose
        c, s = math.cos(yaw0), math.sin(yaw0)
        lim, near = self.vmax, None
        for _, px, py in self.people:
            dx, dy = px - x0, py - y0
            lx, ly = c * dx + s * dy, -s * dx + c * dy
            if lx < 0 or abs(ly) > self.p_hw:
                continue
            if lx < self.p_stop:
                lim, near = 0.0, lx
            elif lx < self.p_slow:
                lim, near = min(lim, self.p_v), lx if near is None else min(near, lx)
        return lim, near

    def on_drive_state(self, msg):
        if len(msg.data) >= 3:
            self.gyro, self.gyro_t = float(msg.data[2]), self.get_clock().now().nanoseconds * 1e-9

    def steering_ok(self, now, v, w):
        """False while the rover has been failing to turn as commanded (gyro), for turning commands."""
        if not self.steer_check or now - self.gyro_t > 0.3:
            return True                                   # no fresh gyro (sim / dry run): no check
        if abs(w) < 0.15:
            self.steer_bad_since = None
            return True                                   # (nearly) straight: steering not needed
        if abs(v) > 0.01:
            following = self.gyro * w > 0 and abs(self.gyro) >= 0.3 * abs(w)
            if following:
                self.steer_bad_since = None
            elif self.steer_bad_since is None:
                self.steer_bad_since = now
            elif now - self.steer_bad_since > 0.8:
                if now >= self.steer_block_until:
                    self.get_logger().warn(f'rover is NOT turning as commanded (w {w:+.2f}, gyro {self.gyro:+.2f} rad/s '
                                           'for 0.8 s - motor power?): no forward motion on turns for 2 s, '
                                           'or it would drive straight into what it is steering around')
                self.steer_block_until = now + 2.0
        return now >= self.steer_block_until

    def watchdog(self):
        # velocity_smoother stops publishing when Nav2 is idle; keep the downstream fed with 0
        now = self.get_clock().now().nanoseconds * 1e-9
        if self.t_cmd is not None and now - self.t_cmd > 0.3:
            self.pub.publish(Twist())

    def on_cmd(self, msg):
        self.t_cmd = self.get_clock().now().nanoseconds * 1e-9
        v_in, w_in = msg.linear.x, msg.angular.z
        out = Twist()
        now = self.get_clock().now().nanoseconds * 1e-9
        s_free, v_safe, v_ppl, limiter = -1.0, self.vmax, self.vmax, 0
        pose = None if self.grid is None else self.pose(self.grid[3])
        if pose is not None and self.grid is not None:
            g = self.grid
            self.body_data = body_grid(g[0], g[1], g[2], self.shadow, pose[:2])
            # already inside the padding of an obstacle (after squeezing through a gap): check
            # moves with the bare footprint, or the move out of it is blocked too (deadlock)
            z = np.zeros(1)
            touching = self.body_sweep_at(z, z, z, pose, self.outline_pad)
            self.outline = self.outline_bare if touching else self.outline_pad
            self.outline_spot = self.outline_bare if touching else self.outline_spot_pad
        if self.grid is None or now - self.grid[4] > self.map_timeout or pose is None:
            limiter = 3
            self.get_logger().warn('local map / pose stale -> stop', throttle_duration_sec=2.0)
        elif abs(v_in) <= self.vmin:
            # turning on the spot: check the real footprint rotated through the next 1.5 s
            if abs(w_in) > 1e-3 and self.spot_turn_blocked(pose, w_in):
                limiter = 1
                self.get_logger().info('obstacle within the turning circle: no spot turn',
                                       throttle_duration_sec=2.0)
            else:
                out.angular.z = w_in
        else:
            direction = 1.0 if v_in > 0 else -1.0
            kappa = max(-2.0, min(2.0, w_in / v_in))
            s_free, bx, by, th = self.free_distance(kappa, pose, direction)
            edge = self.front * direction
            near = self.near if direction > 0 else 0.0
            if direction > 0:
                pth = self.path_in_base(pose)
                # The plan is the backup only if the CURRENT motion is clear for what the rover
                # covers before any correction can act (latency + 0.5 m).
                d_imminent = abs(v_in) * self.tl + 0.5
                if pth is not None and s_free >= d_imminent:
                    s_path = self.sweep(*pth, pose, edge, near, self.hw + self.track_err)
                    if s_path > s_free:
                        s_free, (bx, by, th) = s_path, pth
            # whole-body check of the near part of the same backup path (current arc too)
            s_body = min(self.body_sweep(bx, by, th, pose) if direction > 0 else float('inf'),
                         self.body_sweep(*self.arc(kappa, direction), pose))
            if s_body < float('inf'):
                # stop before the body would touch: leading-edge distance minus the margin
                s_free = min(s_free, s_body + self.m - 0.05)
            v_safe = self.v_safe(s_free)
            # proximity limit: where a corridor `prox_margin` wider is blocked (tight passage,
            # obstacle beside the path) the rover may not exceed v_tight
            s_wide = self.sweep(bx, by, th, pose, edge, near, self.hw + self.prox_margin)
            v_prox = max(self.v_tight, self.v_safe(s_wide))
            v_ppl = self.people_limit(pose)[0] if direction > 0 else self.vmax
            # comfortable stop at the end of the plan (MPPI alone brakes too late and overshoots
            # the goal at speed, then has to turn back in the headland)
            d_end = self.path_remaining() if direction > 0 else None
            v_goal = self.vmax if d_end is None else \
                math.sqrt(2.0 * self.a_goal * max(0.0, d_end - 0.2)) + 0.15
            v = min(abs(v_in), v_safe, v_prox, v_ppl, v_goal,
                    self.vmax if direction > 0 else self.v_reverse)
            if v >= abs(v_in) - 1e-3:
                limiter = 0
            elif v_ppl <= min(v_safe, v_prox, v_goal):
                limiter = 2
            elif v_goal <= min(v_safe, v_prox):
                limiter = 4
            else:
                limiter = 1
            if abs(w_in) > 2.0 * abs(v_in) and v >= self.vmin and \
                    self.spot_turn_blocked(pose, w_in):
                # sharper than the swept arc (radius < 0.5 m): the motion is mostly a rotation,
                # so the rotating footprint must be clear as well
                v, limiter = 0.0, 1
            if v < self.vmin:
                # cannot move along this arc: spot turn instead if the footprint can rotate
                w_turn = max(-self.w_spot, min(self.w_spot, w_in))
                if abs(w_turn) > 1e-3 and not self.spot_turn_blocked(pose, w_turn):
                    out.angular.z = w_turn
            else:
                # scale v and w together: keeps the curvature MPPI asked for (clipping kappa to
                # +-2 used to cut low-speed turn rates by up to 5x)
                out.linear.x = direction * v
                out.angular.z = w_in * v / abs(v_in)
            self.publish_arc(bx, by, th, s_free, limiter, direction)
        if abs(out.linear.x) > 0.0 and not self.steering_ok(now, out.linear.x, out.angular.z):
            out.linear.x, limiter = 0.0, 5                 # turn on the spot only (if it can)
        self.pub.publish(out)
        self.state_pub.publish(Float32MultiArray(data=[
            float(s_free), float(v_safe), float(v_ppl), float(v_in), float(out.linear.x),
            float(limiter)]))

    def publish_arc(self, bx, by, th, s_free, limiter, direction=1.0):
        m = Marker()
        m.header.frame_id = self.base
        m.header.stamp = self.get_clock().now().to_msg()
        m.ns, m.id, m.type, m.action = 'backup', 0, Marker.LINE_STRIP, Marker.ADD
        m.scale.x = 0.08
        m.pose.orientation.w = 1.0
        m.color = [ColorRGBA(r=0.1, g=0.9, b=0.2, a=0.9), ColorRGBA(r=1.0, g=0.6, b=0.0, a=0.9),
                   ColorRGBA(r=1.0, g=0.0, b=1.0, a=0.9), ColorRGBA(r=1.0, g=0.0, b=0.0, a=0.9),
                   ColorRGBA(r=0.2, g=0.6, b=1.0, a=0.9)][limiter]
        k = int(min(len(bx) - 1, s_free / 0.1))
        e = self.front * direction
        for i in range(0, k + 1, 3):
            m.points.append(Point(x=float(bx[i] + np.cos(th[i]) * e),
                                  y=float(by[i] + np.sin(th[i]) * e), z=0.1))
        if len(m.points) >= 2:
            self.marker_pub.publish(m)


def main():
    rclpy.init()
    node = SpeedGovernor()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
