#!/usr/bin/env python3
"""
Headless kinematic simulator of the PVC skid-steer rover, made deliberately pessimistic so that
navigation is tested against the real rover's problems, not an ideal robot:

  * motors (motor_model:=pwm, default since 2026-12-04): /cmd_vel goes through the SAME mixer as
    esp32_bridge (skid_drive.DriveMixer, incl. the gyro yaw loop) to PWM, and the PWM through the
    skid-steer model measured on the real rover (skid_drive.SkidPlant: yaw ~0.39 * (side speed
    difference - 0.065), spin needs >= ~160 PWM, a stopped side stalls the turn). The yaw gain is
    jittered per run (`surface_jitter`) like different ground. motor_model:=ideal is the old
    model: yaw = `yaw_eff` * command. While turning the rotation centre wanders sideways
    (`spin_drift` m/s per rad/s) - the real rover drifted into a cabinet during an in-place spin
  * phantoms: flat things (stone edges, shadows) that perception reports as obstacles from
    0.8-2.5 m but that are not there up close (below the camera view) - the "ghost cell at the
    bumper" of the real runs. They are drivable (no collision).
  * people: discs that stand for a while and then walk away; published like YOLO's dynamic discs
  * motor lag (first order, `motor_tau`) and a dead band (|v| < 0.03 m/s does nothing)
  * the camera sees only forward (`hfov`, `max_range`) and its view is `latency` s old;
    frames drop out now and then (`dropout_rate` per second, `dropout_len` s) like the AMB82 stream
  * depth noise grows with range (`depth_noise` * r^2), a few false obstacle points per frame

It replaces camera + depth_node + esp32_bridge + rtabmap for planning tests. Interfaces are the
same as on the real rover:
  in:   /cmd_vel (Twist, what esp32_bridge would get), /rover/estop
  out:  /perception/obstacles, /perception/ground (PointCloud2, base_footprint, stamped at capture)
        /cmd_odom (open-loop command velocity, as esp32_bridge), /vo/odom (noisy, delayed, gaps)
        /imu/data (gyro yaw rate = true yaw rate + noise + slowly drifting bias, 50 Hz, like the
        levelled MPU6500 from esp32_bridge; imu:=false to compare without it)
        /map + map->odom TF (a "SLAM" grid of everything seen so far, pose = truth, like a
        loop-closed RTAB-Map)
        /sim/truth (Odometry, world frame), /sim/collision (Bool), /sim/markers (world)
The EKF (ekf_skid.yaml) still produces odom->base_footprint from /cmd_odom + /vo/odom.

World: `world` parameter = name of a built-in layout (see WORLDS) - boxes (cx, cy, sx, sy, yaw)
and round posts (cx, cy, r). Start pose (0, 0, 0).
"""
import math
import os
import random
import sys
import time
from collections import deque

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))

import numpy as np
import rclpy
from geometry_msgs.msg import TransformStamped, Twist
from nav_msgs.msg import OccupancyGrid, Odometry
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from sensor_msgs.msg import Imu, PointCloud2, PointField
from std_msgs.msg import Bool
from tf2_ros import TransformBroadcaster
from visualization_msgs.msg import Marker, MarkerArray

from skid_drive import DriveMixer, SkidPlant  # noqa: E402

# boxes: (cx, cy, size_x, size_y, yaw);  posts: (cx, cy, radius)
WORLDS = {
    # the lane in the real test video: wall left, parked motorbike right, pots, a step in the middle
    'lane': dict(
        boxes=[(4.0, 1.6, 9.0, 0.2, 0.0), (4.0, -1.7, 9.0, 0.2, 0.0),     # walls
               (2.2, -1.2, 1.8, 0.6, 0.1),                                # motorbike
               (3.5, 0.2, 0.4, 0.5, 0.3),                                 # crate in the middle
               (6.0, 1.0, 0.6, 0.6, 0.0)],                                # pots
        posts=[(1.2, 1.25, 0.15), (5.0, -0.6, 0.2)]),
    # room-like: cabinets along walls, a box and chair legs in the middle, a doorway
    'room': dict(
        boxes=[(2.5, 2.3, 5.0, 0.6, 0.0), (2.5, -2.3, 5.0, 0.6, 0.0), (5.3, 0.9, 0.2, 2.2, 0.0),
               (5.3, -1.6, 0.2, 1.2, 0.0), (1.8, 0.4, 0.45, 0.35, 0.0), (3.2, -0.9, 0.6, 0.6, 0.5)],
        posts=[(2.6, 1.2, 0.05), (2.9, 1.2, 0.05), (2.6, 1.5, 0.05), (2.9, 1.5, 0.05)]),
    # cluttered yard: many obstacles, narrow gaps (~1.0 m for a 0.66 m wide robot)
    'clutter': dict(
        boxes=[(1.8, 0.0, 0.5, 1.2, 0.0), (3.4, 1.1, 0.5, 1.4, 0.0), (3.4, -1.2, 0.5, 1.3, 0.0),
               (5.2, 0.2, 1.2, 0.5, 0.4), (6.5, -1.0, 0.5, 0.5, 0.0), (6.6, 1.3, 0.6, 0.6, 0.0),
               (4.0, 3.0, 9.0, 0.2, 0.0), (4.0, -3.0, 9.0, 0.2, 0.0)],
        posts=[(2.6, 1.6, 0.2), (4.4, -0.3, 0.15), (7.5, 0.0, 0.25)]),
    # dead end: a U-shaped trap straight ahead; the goal is behind it
    'trap': dict(
        boxes=[(2.5, 0.0, 0.2, 2.0, 0.0), (1.8, 1.0, 1.6, 0.2, 0.0), (1.8, -1.0, 1.6, 0.2, 0.0),
               (4.0, 3.5, 10.0, 0.2, 0.0), (4.0, -3.5, 10.0, 0.2, 0.0)],
        posts=[]),
    'empty': dict(boxes=[], posts=[]),
    # 5 m straight test: a 1.0 m wide box 2.5 m ahead, open field (walls 3 m to each side)
    'block': dict(
        boxes=[(2.5, 0.0, 0.4, 1.0, 0.0), (3.0, 3.0, 10.0, 0.2, 0.0), (3.0, -3.0, 10.0, 0.2, 0.0)],
        posts=[]),
    # same, but the box APPEARS when the rover's front passes x = 1.0 (1.3 m before it):
    # tests replanning around a sudden obstacle instead of stopping
    'popup': dict(
        boxes=[(3.0, 3.0, 10.0, 0.2, 0.0), (3.0, -3.0, 10.0, 0.2, 0.0)],
        posts=[], popup=[(1.0, (2.5, 0.0, 0.4, 1.0, 0.0))]),
    # the last real goal of 2026-12-03 (054928 #2), approximately: a box ahead, the parked
    # motorbike to the right, a raised step/platform with the goal (6.55, -2.95) at its foot,
    # a wall on the left, and a few phantom stone edges
    'yard': dict(
        boxes=[(2.1, 0.15, 0.5, 0.5, 0.0),            # box in the way
               (3.6, -1.3, 1.8, 0.6, 0.5),            # motorbike
               (7.6, -3.0, 0.8, 3.0, 0.0),            # raised step / platform (goal at its foot)
               (4.0, 2.2, 12.0, 0.2, 0.0),            # wall left
               (4.0, -5.2, 12.0, 0.2, 0.0)],          # wall right
        posts=[(5.6, 0.4, 0.2)],                       # pot
        phantoms=[(1.2, -0.5, 0.08), (4.8, -1.9, 0.08), (5.5, -2.6, 0.06)]),
    # a person stands in the lane 2.6 m ahead for 9 s, then walks off to the left
    'person': dict(
        boxes=[(3.0, 2.0, 10.0, 0.2, 0.0), (3.0, -2.0, 10.0, 0.2, 0.0)],
        posts=[], people=[(2.6, 0.0, 0.25, 0.0, 9.0, (0.0, 0.6))]),
    # phantom stone edges right on the path (the real 053905 ghost cell), open lane
    'phantom': dict(
        boxes=[(3.0, 2.0, 10.0, 0.2, 0.0), (3.0, -2.0, 10.0, 0.2, 0.0)],
        posts=[], phantoms=[(1.6, 0.05, 0.08), (3.0, -0.25, 0.08), (3.4, 0.3, 0.06)]),
    # a wall across the lane with a 1.2 m doorway off to the side (needs a sharp turn)
    'door': dict(
        boxes=[(3.0, 1.15, 0.2, 2.1, 0.0), (3.0, -1.85, 0.2, 0.7, 0.0),
               (3.0, 2.5, 10.0, 0.2, 0.0), (3.0, -2.3, 10.0, 0.2, 0.0)],
        posts=[]),
}


def make_cloud(points, frame, stamp):
    msg = PointCloud2()
    msg.header.frame_id, msg.header.stamp = frame, stamp
    msg.height, msg.width = 1, len(points)
    msg.fields = [PointField(name=n, offset=4 * i, datatype=PointField.FLOAT32, count=1)
                  for i, n in enumerate('xyz')]
    msg.is_bigendian, msg.point_step, msg.row_step, msg.is_dense = False, 12, 12 * len(points), True
    msg.data = np.asarray(points, np.float32).tobytes()
    return msg


class World:
    def __init__(self, spec):
        self.segs = []          # wall segments for ray casting: (x1, y1, x2, y2)
        self.boxes = spec['boxes']
        self.posts = spec['posts']
        self.polys = []
        for cx, cy, sx, sy, yaw in self.boxes:
            c, s = math.cos(yaw), math.sin(yaw)
            pts = [(cx + c * dx - s * dy, cy + s * dx + c * dy)
                   for dx, dy in ((sx / 2, sy / 2), (-sx / 2, sy / 2), (-sx / 2, -sy / 2), (sx / 2, -sy / 2))]
            self.polys.append(pts)
            for i in range(4):
                self.segs.append((*pts[i], *pts[(i + 1) % 4]))
        self.segs = np.array(self.segs, float).reshape(-1, 4)
        self.post_arr = np.array(self.posts, float).reshape(-1, 3)

    def raycast(self, ox, oy, angles, max_r):
        """distance along each world-frame angle to the first obstacle (max_r if none)."""
        dx, dy = np.cos(angles), np.sin(angles)
        r = np.full(len(angles), max_r)
        if len(self.segs):
            x1, y1, x2, y2 = (self.segs[:, i][None, :] for i in range(4))
            ex, ey = x2 - x1, y2 - y1
            den = dx[:, None] * ey - dy[:, None] * ex
            with np.errstate(divide='ignore', invalid='ignore'):
                t = ((x1 - ox) * ey - (y1 - oy) * ex) / den
                u = ((x1 - ox) * dy[:, None] - (y1 - oy) * dx[:, None]) / den
            hit = (np.abs(den) > 1e-9) & (t > 0) & (u >= 0) & (u <= 1)
            r = np.minimum(r, np.where(hit, t, np.inf).min(axis=1))
        for cx, cy, rad in self.post_arr:
            fx, fy = ox - cx, oy - cy
            b = fx * dx + fy * dy
            c = fx * fx + fy * fy - rad * rad
            disc = b * b - c
            with np.errstate(invalid='ignore'):
                t = -b - np.sqrt(disc)
            r = np.where((disc > 0) & (t > 0), np.minimum(r, t), r)
        return r

    def footprint_clearance(self, x, y, yaw, half_l, half_w):
        """min distance from the robot rectangle to any obstacle (negative-ish 0 = touching)."""
        c, s = math.cos(yaw), math.sin(yaw)
        best = 9.0
        # sample the footprint outline
        pts = []
        for t in np.linspace(-1, 1, 9):
            pts += [(half_l, t * half_w), (-half_l, t * half_w), (t * half_l, half_w), (t * half_l, -half_w)]
        P = np.array([(x + c * a - s * b, y + s * a + c * b) for a, b in pts])
        for poly in self.polys:
            best = min(best, self._poly_dist(P, poly))
        for cx, cy, rad in self.post_arr:
            best = min(best, float(np.min(np.hypot(P[:, 0] - cx, P[:, 1] - cy))) - rad)
        return best

    @staticmethod
    def _poly_dist(P, poly):
        # distance from points to polygon (0 if inside)
        q = np.array(poly)
        d = np.full(len(P), np.inf)
        inside = np.zeros(len(P), bool)
        for i in range(len(q)):
            a, b = q[i], q[(i + 1) % len(q)]
            ab = b - a
            t = np.clip(((P - a) @ ab) / (ab @ ab), 0, 1)
            proj = a + t[:, None] * ab
            d = np.minimum(d, np.hypot(*(P - proj).T))
            cond = ((a[1] > P[:, 1]) != (b[1] > P[:, 1])) & \
                (P[:, 0] < (b[0] - a[0]) * (P[:, 1] - a[1]) / (b[1] - a[1] + 1e-12) + a[0])
            inside ^= cond
        d[inside] = 0.0
        return float(d.min())


class PvcSim(Node):

    def __init__(self):
        super().__init__('pvc_sim')
        p = self.declare_parameter
        p('world', 'lane')
        p('rate', 50.0)
        p('camera_rate', 15.0)
        p('latency', 0.45)          # s, image capture -> perception output (AMB82 measured 0.4-0.5)
        p('hfov', 1.75)             # rad (~100 deg, undistorted AMB82)
        p('max_range', 4.0)
        p('cam_x', 0.22)
        p('cam_z', 0.381)
        p('yaw_eff', 0.75)
        p('spin_drift', 0.06)
        p('motor_tau', 0.15)
        p('depth_noise', 0.03)
        p('dropout_rate', 0.05)     # dropouts per second
        p('dropout_len', 1.2)
        p('half_length', 0.432)     # true body (34 in long, 28 in wide, measured 2026-12-03)
        p('half_width', 0.356)
        p('seed', 1)
        p('imu', True)
        p('motor_model', 'pwm')       # pwm: bridge mixer + measured skid model | ideal: yaw_eff
        p('surface_jitter', 0.15)     # +- fraction of the yaw gain, drawn once per run
        p('phantom_flicker', 0.8)     # probability a phantom in range is reported in a frame
        p('gyro_noise', 0.003)        # rad/s per sample
        p('gyro_bias_walk', 0.0005)   # rad/s per sqrt(s): bias the firmware has not removed yet
        gp = lambda n: self.get_parameter(n).value  # noqa: E731
        self.g = {n: gp(n) for n in ('latency', 'hfov', 'max_range', 'cam_x', 'cam_z', 'yaw_eff',
                                      'spin_drift', 'motor_tau', 'depth_noise', 'dropout_rate',
                                      'dropout_len', 'half_length', 'half_width')}
        random.seed(gp('seed'))
        np.random.seed(gp('seed'))
        self.world_spec = dict(WORLDS[gp('world')])
        self.world_spec['boxes'] = list(self.world_spec['boxes'])
        self.world_spec['posts'] = list(self.world_spec['posts'])
        self.static_posts = list(self.world_spec['posts'])
        self.phantoms = list(self.world_spec.get('phantoms', []))
        self.people = list(self.world_spec.get('people', []))   # (x, y, r, t_on, t_off, (vx, vy))
        self.people_on = None
        self.motor_model = gp('motor_model')
        jit = gp('surface_jitter')
        self.mixer = DriveMixer()
        self.plant = SkidPlant(gain=0.39 * (1.0 + random.uniform(-jit, jit)))
        self.phantom_p = gp('phantom_flicker')
        self.pub_dyn = None
        self.gyro_meas = 0.0
        self.t_start = None           # people timeline starts with the first motion command
        self.popups = list(self.world_spec.get('popup', []))   # (trigger x of the rover front, box)
        self.world = World(self.world_spec)
        self.x = self.y = self.yaw = 0.0
        self.v = self.w = 0.0
        self.cmd, self.cmd_t = Twist(), 0.0
        self.estop = False
        self.drift_dir = 1.0
        self.collisions = 0
        self.in_collision = False
        self.min_clear = 9.0
        self.dropout_until = 0.0
        self.pending = deque()       # (publish_time, obstacle cloud, ground cloud, stamp, vo)
        self.dt = 1.0 / gp('rate')
        self.step_t = None
        self.cmdodom_t = 0.0
        self.imu_on, self.gyro_noise, self.gyro_walk = gp('imu'), gp('gyro_noise'), gp('gyro_bias_walk')
        self.gyro_bias = 0.0
        # "SLAM" occupancy grid of what has been seen (world frame = map)
        self.res, self.gw, self.gh, self.ox, self.oy = 0.05, 400, 300, -5.0, -7.5
        self.log_odds = np.zeros((self.gh, self.gw), np.float32)
        # odom drift for map->odom (EKF integrates noisy velocities; truth stays in the map)
        self.odom_pose = None

        self.create_subscription(Twist, 'cmd_vel', self.on_cmd, 10)
        self.create_subscription(Bool, '/rover/estop', lambda m: setattr(self, 'estop', m.data), 10)
        self.create_subscription(Odometry, '/odometry/filtered', self.on_ekf, 10)
        self.pub_obs = self.create_publisher(PointCloud2, '/perception/obstacles', 5)
        self.pub_gnd = self.create_publisher(PointCloud2, '/perception/ground', 5)
        self.pub_dyn = self.create_publisher(PointCloud2, '/perception/dynamic', 5)
        self.pub_mov = self.create_publisher(PointCloud2, '/perception/movers', 5)   # people (as perception_node)
        self.pub_cmdodom = self.create_publisher(Odometry, '/cmd_odom', 10)
        self.pub_vo = self.create_publisher(Odometry, '/vo/odom', 10)
        self.pub_imu = self.create_publisher(Imu, '/imu/data', 50)
        self.pub_truth = self.create_publisher(Odometry, '/sim/truth', 10)
        self.pub_coll = self.create_publisher(Bool, '/sim/collision', 10)
        self.pub_mk = self.create_publisher(MarkerArray, '/sim/markers', 1)
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.pub_map = self.create_publisher(OccupancyGrid, '/map', latched)
        self.tfb = TransformBroadcaster(self)
        self.create_timer(self.dt, self.step)
        self.create_timer(1.0 / gp('camera_rate'), self.camera)
        self.create_timer(0.01, self.flush)
        self.create_timer(1.0, self.publish_map)
        self.create_timer(0.5, self.publish_markers)
        self.get_logger().info(f'pvc_sim ready: world={gp("world")} motors={self.motor_model} '
                               f'yaw gain {self.plant.gain:.2f}')

    # ------------------------------------------------------------------ dynamics
    def on_cmd(self, msg):
        self.cmd, self.cmd_t = msg, time.time()

    def update_people(self, tnow):
        """People present between t_on and t_off (s after start); then they walk off at (vx, vy)
        and vanish 3 s later. The collision world is rebuilt when the set changes."""
        if not self.people:
            return
        if self.t_start is None and (abs(self.cmd.linear.x) > 0.01 or abs(self.cmd.angular.z) > 0.01):
            self.t_start = tnow
        t = 0.0 if self.t_start is None else tnow - self.t_start
        on = []
        self.people_k = getattr(self, 'people_k', {})
        for i, (px, py, pr, t_on, t_off, (vx, vy)) in enumerate(self.people):
            if t < t_on or t > t_off + 3.0 + self.people_k.get(i, (0.0, 0.0))[1]:
                continue
            k, hold = self.people_k.get(i, (0.0, 0.0))
            if t > t_off:
                # walking; a person stops rather than walk into the rover (real people step aside)
                k_new = k + (tnow - getattr(self, 'people_t', tnow))
                nx_, ny_ = px + vx * k_new, py + vy * k_new
                if math.hypot(nx_ - self.x, ny_ - self.y) - pr < 0.75:
                    hold += tnow - getattr(self, 'people_t', tnow)
                else:
                    k = k_new
                self.people_k[i] = (k, hold)
            on.append((px + vx * k, py + vy * k, pr))
        self.people_t = tnow
        moved = self.people_on is None or len(on) != len(self.people_on) or \
            any(math.hypot(a[0] - b[0], a[1] - b[1]) > 0.05 for a, b in zip(on, self.people_on))
        if moved:
            self.people_on = on
            self.world_spec['posts'] = self.static_posts + on
            self.world = World(self.world_spec)

    def on_ekf(self, msg):
        q = msg.pose.pose.orientation
        self.odom_pose = (msg.pose.pose.position.x, msg.pose.pose.position.y,
                          math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z)))

    def step(self):
        g = self.g
        # integrate over the real elapsed time: on the Jetson this node cannot keep 50 Hz (one core
        # at 100 %), and a fixed dt made the simulated rover move/turn ~4x slower than the
        # velocities it reported, while the EKF integrates in wall-clock time
        tnow = time.time()
        dt = self.dt if self.step_t is None else min(max(tnow - self.step_t, 0.0), 0.1)
        self.step_t = tnow
        fresh = time.time() - self.cmd_t < 0.5 and not self.estop
        tv = max(-0.45, min(0.45, self.cmd.linear.x)) if fresh else 0.0
        tw = max(-0.6, min(0.6, self.cmd.angular.z)) if fresh else 0.0
        self.update_people(tnow)
        if self.motor_model == 'pwm':
            # same mixer as esp32_bridge (gyro loop on the simulated gyro), then the measured plant
            pl, pr = self.mixer.mix(tv, tw, self.gyro_meas if self.imu_on else None, 0.02, dt)
            pv, pw = self.plant(pl, pr)
            odom_v, odom_w = self.mixer.last if (pl or pr) else (0.0, 0.0)
        else:
            if abs(tv) < 0.03 and abs(tw) < 0.08:   # motor dead band
                tv = tw = 0.0
            pv, pw = tv, tw * g['yaw_eff']
            odom_v, odom_w = tv, tw
        a = min(1.0, dt / g['motor_tau'])
        self.v += a * (pv - self.v)
        self.w += a * (pw - self.w)
        if abs(tw) > 0.2 and random.random() < 0.002:
            self.drift_dir = -self.drift_dir     # the slipping side changes now and then
        lat = g['spin_drift'] * abs(self.w) * self.drift_dir
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        nx = self.x + (self.v * c - lat * s) * dt
        ny = self.y + (self.v * s + lat * c) * dt
        nyaw = self.yaw + self.w * dt
        clear = self.world.footprint_clearance(nx, ny, nyaw, g['half_length'], g['half_width'])
        if clear <= 0.0:
            # contact: the rover is stopped by the obstacle (it does not pass through)
            if not self.in_collision:
                self.collisions += 1
                self.get_logger().error(f'COLLISION #{self.collisions} at ({nx:.2f}, {ny:.2f})')
            self.in_collision = True
            self.v = self.w = 0.0
        else:
            self.in_collision = False
            self.x, self.y, self.yaw = nx, ny, math.atan2(math.sin(nyaw), math.cos(nyaw))
        self.min_clear = min(self.min_clear, max(clear, 0.0))
        for item in [pu for pu in self.popups if self.x + g['half_length'] >= pu[0]]:
            self.popups.remove(item)
            self.world_spec['boxes'].append(item[1])
            self.world = World(self.world_spec)
            self.get_logger().warn(f'POPUP obstacle appeared at {item[1][:2]} (rover x={self.x:.2f})')
        self.pub_coll.publish(Bool(data=self.in_collision))

        now = self.get_clock().now().to_msg()
        t = Odometry()
        t.header.stamp, t.header.frame_id, t.child_frame_id = now, 'map', 'base_footprint'
        t.pose.pose.position.x, t.pose.pose.position.y = self.x, self.y
        t.pose.pose.orientation.z, t.pose.pose.orientation.w = math.sin(self.yaw / 2), math.cos(self.yaw / 2)
        t.twist.twist.linear.x, t.twist.twist.angular.z = self.v, self.w
        t.twist.twist.linear.y = self.min_clear            # report min clearance so far (test tools)
        t.twist.twist.linear.z = float(self.collisions)
        self.pub_truth.publish(t)

        # open-loop command odometry, like esp32_bridge (it does not know about slip)
        o = Odometry()
        o.header.stamp, o.header.frame_id, o.child_frame_id = now, 'odom', 'base_footprint'
        o.twist.twist.linear.x, o.twist.twist.angular.z = odom_v, odom_w
        cov = [0.0] * 36
        cov[0], cov[7], cov[35] = 0.04, 0.01, 0.09
        cov[14] = cov[21] = cov[28] = 1e6
        o.twist.covariance = cov
        if tnow - self.cmdodom_t >= 0.1:     # 10 Hz like the bridge (independent of the step rate)
            self.cmdodom_t = tnow
            self.pub_cmdodom.publish(o)

        if self.imu_on:
            self.gyro_bias += random.gauss(0.0, self.gyro_walk * math.sqrt(dt))
            self.gyro_bias = max(-0.01, min(0.01, self.gyro_bias))
            m = Imu()
            m.header.stamp, m.header.frame_id = now, 'base_footprint'
            m.angular_velocity.z = self.w + self.gyro_bias + random.gauss(0.0, self.gyro_noise)
            self.gyro_meas = m.angular_velocity.z
            m.linear_acceleration.z = 9.81
            m.orientation.w = 1.0
            m.orientation_covariance = [0.003, 0.0, 0.0, 0.0, 0.003, 0.0, 0.0, 0.0, 1e3]
            m.angular_velocity_covariance = [1e-4, 0.0, 0.0, 0.0, 1e-4, 0.0, 0.0, 0.0, 1e-4]
            m.linear_acceleration_covariance = [0.04, 0.0, 0.0, 0.0, 0.04, 0.0, 0.0, 0.0, 0.04]
            self.pub_imu.publish(m)

        # map -> odom: the correction a loop-closed SLAM would publish (truth vs EKF odom)
        if self.odom_pose is not None:
            ox, oy, oyaw = self.odom_pose
            dyaw = self.yaw - oyaw
            cd, sd = math.cos(dyaw), math.sin(dyaw)
            tx = self.x - (cd * ox - sd * oy)
            ty = self.y - (sd * ox + cd * oy)
            tf = TransformStamped()
            tf.header.stamp, tf.header.frame_id, tf.child_frame_id = now, 'map', 'odom'
            tf.transform.translation.x, tf.transform.translation.y = tx, ty
            tf.transform.rotation.z, tf.transform.rotation.w = math.sin(dyaw / 2), math.cos(dyaw / 2)
            self.tfb.sendTransform(tf)

    # ------------------------------------------------------------------ camera
    def camera(self):
        g = self.g
        tnow = time.time()
        if tnow < self.dropout_until:
            return
        if random.random() < g['dropout_rate'] / 15.0:
            self.dropout_until = tnow + g['dropout_len']
            return
        stamp = self.get_clock().now().to_msg()
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        cx, cy = self.x + g['cam_x'] * c, self.y + g['cam_x'] * s
        rel = np.linspace(-g['hfov'] / 2, g['hfov'] / 2, 120)
        r = self.world.raycast(cx, cy, self.yaw + rel, g['max_range'] + 0.5)
        # ground visible only beyond the near blind zone (camera pitch): ~0.35 m in front of the lens
        obs, gnd = [], []
        for a, d in zip(rel, r):
            dn = d * (1 + np.random.randn() * g['depth_noise'] * max(d, 0.5))
            ca, sa = math.cos(a), math.sin(a)
            if d < g['max_range']:
                for z in (0.1, 0.25, 0.4):
                    obs.append((g['cam_x'] + dn * ca, dn * sa, z))
            for rr in np.arange(0.35, min(d, g['max_range']) - 0.05, 0.15):
                gnd.append((g['cam_x'] + rr * ca, rr * sa, 0.0))
            self.mark_seen(cx, cy, self.yaw + a, d)
        # phantoms: reported as obstacle only from 0.8-2.5 m of the lens (flat edge seen at a
        # grazing angle); closer they are below the view / look like floor
        for px, py, pr in self.phantoms:
            dx, dy = px - cx, py - cy
            lx, ly = c * dx + s * dy, -s * dx + c * dy
            rng = math.hypot(lx, ly)
            if 0.8 < rng < 2.5 and abs(math.atan2(ly, lx)) < g['hfov'] / 2 and random.random() < self.phantom_p:
                for k in range(10):
                    a2 = random.uniform(0, 2 * math.pi)
                    rr2 = random.uniform(0, pr)
                    obs.append((g['cam_x'] + lx + rr2 * math.cos(a2), ly + rr2 * math.sin(a2), 0.09))
        dyn = []
        for (px, py, pr, *_rest) in (self.people_on or []):
            dx, dy = px - cx, py - cy
            lx, ly = c * dx + s * dy, -s * dx + c * dy
            if 0.3 < math.hypot(lx, ly) < g['max_range'] + 1.0 and abs(math.atan2(ly, lx)) < g['hfov'] / 2:
                for rr2 in (0.225, 0.45):       # like perception_node's DYNAMIC person disc
                    for a2 in np.linspace(0, 2 * np.pi, 24, endpoint=False):
                        for z in (0.2, 0.6):
                            dyn.append((g['cam_x'] + lx + rr2 * math.cos(a2), ly + rr2 * math.sin(a2), z))
        for _ in range(np.random.poisson(1.0)):   # spurious points (depth noise on texture)
            rr, aa = random.uniform(0.8, 4.0), random.uniform(-0.8, 0.8)
            obs.append((g['cam_x'] + rr * math.cos(aa), rr * math.sin(aa), 0.15))
        vo = (self.v + np.random.randn() * 0.02, self.w + np.random.randn() * 0.03)
        if random.random() < 0.1:
            vo = None                              # VO tracking lost on this frame
        self.pending.append((tnow + g['latency'], np.array(obs).reshape(-1, 3),
                             np.array(gnd).reshape(-1, 3), stamp, vo, np.array(dyn).reshape(-1, 3)))

    def flush(self):
        while self.pending and self.pending[0][0] <= time.time():
            _, obs, gnd, stamp, vo, dyn = self.pending.popleft()
            self.pub_obs.publish(make_cloud(obs, 'base_footprint', stamp))
            self.pub_dyn.publish(make_cloud(dyn, 'base_footprint', stamp))
            self.pub_mov.publish(make_cloud(dyn, 'base_footprint', stamp))
            self.pub_gnd.publish(make_cloud(gnd, 'base_footprint', stamp))
            if vo is not None:
                o = Odometry()
                o.header.stamp, o.header.frame_id, o.child_frame_id = stamp, 'odom', 'base_footprint'
                o.twist.twist.linear.x, o.twist.twist.angular.z = vo
                cov = [0.0] * 36
                cov[0], cov[7], cov[35] = 0.0025, 0.0025, 0.005
                cov[14] = cov[21] = cov[28] = 1e6
                o.twist.covariance = cov
                self.pub_vo.publish(o)

    # ------------------------------------------------------------------ "SLAM" map
    def mark_seen(self, x0, y0, ang, d):
        dmax = min(d, self.g['max_range'])
        for rr in np.arange(0.3, dmax, self.res):
            i, j = int((y0 + rr * math.sin(ang) - self.oy) / self.res), int((x0 + rr * math.cos(ang) - self.ox) / self.res)
            if 0 <= i < self.gh and 0 <= j < self.gw:
                self.log_odds[i, j] = max(self.log_odds[i, j] - 0.4, -2.0)
        if d < self.g['max_range']:
            i, j = int((y0 + d * math.sin(ang) - self.oy) / self.res), int((x0 + d * math.cos(ang) - self.ox) / self.res)
            if 0 <= i < self.gh and 0 <= j < self.gw:
                self.log_odds[i, j] = min(self.log_odds[i, j] + 0.9, 3.0)

    def publish_map(self):
        m = OccupancyGrid()
        m.header.stamp, m.header.frame_id = self.get_clock().now().to_msg(), 'map'
        m.info.resolution, m.info.width, m.info.height = self.res, self.gw, self.gh
        m.info.origin.position.x, m.info.origin.position.y = self.ox, self.oy
        m.info.origin.orientation.w = 1.0
        L = self.log_odds
        data = np.full(L.shape, -1, np.int8)
        data[L < -0.5] = 0
        data[L > 0.8] = 100
        m.data = data.ravel().tolist()
        self.pub_map.publish(m)

    def publish_markers(self):
        ma = MarkerArray()
        for k, (cx, cy, sx, sy, yaw) in enumerate(self.world.boxes):
            mk = Marker()
            mk.header.frame_id, mk.ns, mk.id, mk.type = 'map', 'world', k, Marker.CUBE
            mk.pose.position.x, mk.pose.position.y, mk.pose.position.z = cx, cy, 0.25
            mk.pose.orientation.z, mk.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
            mk.scale.x, mk.scale.y, mk.scale.z = sx, sy, 0.5
            mk.color.r, mk.color.g, mk.color.b, mk.color.a = 0.6, 0.4, 0.2, 0.8
            ma.markers.append(mk)
        people = set(map(tuple, self.people_on or []))
        posts = [(p_, 'people' if tuple(p_) in people else 'posts') for p_ in self.world.posts] + \
            [(p_, 'phantoms') for p_ in self.phantoms]
        for k, ((cx, cy, rad), ns) in enumerate(posts):
            mk = Marker()
            mk.header.frame_id, mk.ns, mk.id, mk.type = 'map', ns, k, Marker.CYLINDER
            mk.pose.position.x, mk.pose.position.y, mk.pose.position.z = cx, cy, 0.25
            mk.pose.orientation.w = 1.0
            mk.scale.x = mk.scale.y = 2 * rad
            mk.scale.z = 0.5
            mk.color.r, mk.color.g, mk.color.b, mk.color.a = 0.3, 0.3, 0.3, 0.8
            ma.markers.append(mk)
        self.pub_mk.publish(ma)


def main():
    rclpy.init()
    node = PvcSim()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
