#!/usr/bin/env python3
"""
Drivability map of the PVC rover (odom frame, scrolls with the rover). 2026-12-04 rewrite of the
3-state known-space map (vineyard_rover_algorithm / ROG-Map idea) after the real runs of
2026-12-03, where short memories and sticky ghosts made the rover wait for minutes:

  * reversing was impossible - free cells expired after 8 s and there is no rear camera, so the
    ground the rover had just driven over was "unknown" and the governor refused to back up
  * one false obstacle cell under the camera's view (blind zone at the bumper) blocked every
    move for 15 s; YOLO person discs stayed 15 s after the person had left

Layers (per cell, times in seconds):
  driven     the rover's body stood here. Certainly drivable: kept `driven_memory` (180 s)
  seen free  inside the camera's free-space fan (/perception/freespace): kept `free_memory` (40 s)
  occupied   obstacle points (/perception/obstacles), confirmed in 2 frames within
             `confirm_window`. How long it is kept depends on the EVIDENCE: each frame that
             confirms it adds 1.5 s for the first `ghost_hits` frames, then `occ_per_hit` s,
             between `occ_min` and `occ_max`. A box seen in 10 frames is remembered ~32 s, a wall
             seen for 5 s (25 frames) ~150 s - longer than seen-free, so an obstacle that has left
             the camera view (beside / behind the rover) is not forgotten before the free space
             around it; a cell hit in 2-3 frames by depth noise only 5-6 s.
             Isolated weak cells (no occupied neighbour) are dropped after `ghost_life`.
             Seen free later (well inside the fan) or driven over: cleared at once (newer wins).
  dynamic    people / animals / vehicles (/perception/dynamic, YOLO discs): only while they are
             reported, plus `dyn_decay` (1.5 s). Never remembered - they move.
             2026-12-09: the depth points of PEOPLE / animals (/perception/movers discs) do not
             add static evidence either. Before, a person standing in front of the rover for 10 s
             built up 'occupied' cells kept up to 150 s; once the rover moved, those cells sat at the
             bumper / beside it where the camera cannot see -> "touching", "blocked: waiting".
  unknown    everything else - never assumed free

Published at `publish_hz`:
  /local_map         OccupancyGrid (odom): 0 driven, 1 seen free, 100 occupied (incl. dynamic),
                     -1 unknown. Costmaps read both 0 and 1 as free (StaticLayer, trinary); the
                     governor and navigator reverse ONLY over driven (0) ground - seen-free cells
                     beside an obstacle may be a side of it the camera never saw (sim 2026-12-04).
                     Global planner, governor and navigator use it.
  /local_map/memory  OccupancyGrid, same grid: 0 unknown, 30 seen-free, 60 driven, 100 occupied
                     (visualisation / recorder only)
Messages are integrated with the pose at their own stamp (camera latency ~0.45 s).
"""
import array

import cv2
import numpy as np
import rclpy
from geometry_msgs.msg import PolygonStamped
from nav_msgs.msg import OccupancyGrid
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import PointCloud2
from std_srvs.srv import Trigger
from tf2_ros import Buffer, TransformListener

QOS = QoSProfile(depth=2, reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST)
NEVER = -1e9


def tf_to_mat(tf):
    t, q = tf.transform.translation, tf.transform.rotation
    yaw = np.arctan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, t.x], [s, c, t.y], [0, 0, 1.0]])


class LocalMap(Node):
    def __init__(self):
        super().__init__('local_map')
        p = self.declare_parameter
        p('frame', 'odom')
        p('base_frame', 'base_footprint')
        p('size', 24.0)               # m, square, scrolls with the rover
        p('resolution', 0.05)
        p('free_memory', 40.0)        # s, seen-free ground stays drivable (no rear camera)
        p('driven_memory', 180.0)     # s, ground the body stood on stays drivable
        p('occ_min', 2.0)             # s, lifetime of a just-confirmed obstacle cell
        p('occ_per_hit', 4.0)         # s added per confirming frame beyond ghost_hits (1.5 forgot a
                                      # box beside the rover, out of view, and it spun into it: sim 12-04)
        p('occ_max', 150.0)           # s (a confirmed obstacle outlives seen-free memory)
        p('ghost_life', 2.5)          # s, isolated cell with little evidence
        p('ghost_hits', 4)            # "little evidence": fewer confirming frames than this
        p('dyn_decay', 1.5)           # s, people/animal discs after the last report
        p('mover_mask', 0.7)          # s, static points within a person/animal disc this recent are ignored
        p('publish_hz', 10.0)
        p('mark_range', 4.5)          # m, obstacle points farther than this are not marked
        # m from the base centre: nearer obstacle points are ignored. The bottom edge of the image
        # (undistortion margin, ~0.5 m ahead) gave a false cell at the bumper that the camera can
        # never see again (real run 2026-12-03 'Optimizer fail to compute path').
        p('min_mark_range', 0.62)
        p('clear_radius', 0.9)          # m, /local_map/clear_around forgets static obstacles within this
        p('min_points_far', 2)        # beyond 2.5 m a cell needs this many points (depth noise)
        p('min_points_near', 3)       # within 2.5 m (dense points): one noisy point is not an obstacle
        # a cell becomes occupied only when hit in 2 frames within this time (stone paving flicker)
        p('confirm_window', 1.5)
        p('body_half_length', 0.44)   # the rover stands here: those cells are driven
        p('body_half_width', 0.36)
        p('tf_wait', 0.6)             # s to wait for the pose at a message's stamp
        gp = lambda n: self.get_parameter(n).value  # noqa: E731
        self.frame, self.base = gp('frame'), gp('base_frame')
        self.res = gp('resolution')
        self.n = int(round(gp('size') / self.res))
        self.free_mem, self.drv_mem = gp('free_memory'), gp('driven_memory')
        self.occ_min, self.occ_per_hit, self.occ_max = gp('occ_min'), gp('occ_per_hit'), gp('occ_max')
        self.ghost_life, self.ghost_hits = gp('ghost_life'), gp('ghost_hits')
        self.dyn_decay = gp('dyn_decay')
        self.mover_mask = gp('mover_mask')
        self.mark_range, self.min_far = gp('mark_range'), gp('min_points_far')
        self.min_near, self.confirm = gp('min_points_near'), gp('confirm_window')
        self.min_mark = gp('min_mark_range')
        self.tf_wait = gp('tf_wait')
        self.body = np.array([[x, y, 1.0] for x, y in [(1, 1), (1, -1), (-1, -1), (-1, 1)]]) * \
            [gp('body_half_length'), gp('body_half_width'), 1.0]
        shape = (self.n, self.n)
        self.t_free = np.full(shape, NEVER)
        self.t_drv = np.full(shape, NEVER)
        self.t_occ = np.full(shape, NEVER)
        self.t_hit = np.full(shape, NEVER)        # last unconfirmed hit
        self.t_dyn = np.full(shape, NEVER)
        self.t_mov = np.full(shape, NEVER)        # person / animal disc (mask for static evidence)
        self.n_occ = np.zeros(shape, np.float32)  # confirming frames (evidence)
        self.origin = None
        self.pending, self.n_dropped = [], 0
        self.tf_buf = Buffer()
        self.tf_l = TransformListener(self.tf_buf, self)
        self.create_subscription(PolygonStamped, '/perception/freespace', lambda m: self.enqueue('free', m), QOS)
        self.create_subscription(PointCloud2, '/perception/obstacles', lambda m: self.enqueue('obs', m), QOS)
        self.create_subscription(PointCloud2, '/perception/dynamic', lambda m: self.enqueue('dyn', m), QOS)
        self.create_subscription(PointCloud2, '/perception/movers', lambda m: self.enqueue('mov', m), QOS)
        self.pub = self.create_publisher(OccupancyGrid, '/local_map', 2)
        self.pub_mem = self.create_publisher(OccupancyGrid, '/local_map/memory', 2)
        # "clear around the robot" (as Nav2's ClearCostmapAroundRobot): static obstacles within
        # clear_radius are forgotten. Stale cells behind the rover - out of the camera's view, e.g.
        # left from carrying / placing it - blocked every spot turn on the real rover (2026-12-04).
        # What the camera sees in front comes back within 2 frames.
        self.clear_radius = gp('clear_radius')
        self.create_service(Trigger, '/local_map/clear_around', self.on_clear)
        self.create_timer(0.02, self.drain)
        self.create_timer(1.0 / gp('publish_hz'), self.publish)
        self.get_logger().info(
            f'drivability map {gp("size")} m @ {self.res} m in {self.frame}: driven {self.drv_mem:.0f} s, '
            f'seen-free {self.free_mem:.0f} s, obstacles {self.occ_min:.0f}-{self.occ_max:.0f} s by evidence, '
            f'people {self.dyn_decay} s')

    @staticmethod
    def t_of(stamp):
        return stamp.sec + 1e-9 * stamp.nanosec

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def lookup(self, stamp):
        """Pose at exactly `stamp` (never the latest instead: a stale pose while turning smears
        obstacles sideways)."""
        try:
            return tf_to_mat(self.tf_buf.lookup_transform(self.frame, self.base, stamp))
        except Exception:  # noqa: BLE001
            return None

    def enqueue(self, kind, msg):
        self.pending.append((kind, msg))
        self.drain()

    def drain(self):
        if not self.pending:
            return
        now = self.now()
        keep = []
        for kind, msg in self.pending:
            T = self.lookup(rclpy.time.Time.from_msg(msg.header.stamp))
            if T is None:
                if now - self.t_of(msg.header.stamp) < self.tf_wait:
                    keep.append((kind, msg))
                else:
                    self.n_dropped += 1
                    if self.n_dropped % 20 == 1:
                        self.get_logger().warn(f'{self.n_dropped} perception messages dropped: no pose '
                                               f'at their stamp within {self.tf_wait} s')
                continue
            if kind == 'free':
                self.mark_free(msg, T)
            elif kind == 'obs':
                self.mark_obs(msg, T)
            elif kind == 'mov':
                self.mark_dyn(msg, T, self.t_mov)
            else:
                self.mark_dyn(msg, T)
        self.pending = keep

    # ------------------------------------------------------------------ grid bookkeeping
    def recenter(self, x, y):
        half = self.n * self.res / 2
        if self.origin is None:
            self.origin = np.array([x - half, y - half])
            return
        c = self.origin + half
        if abs(x - c[0]) < half / 3 and abs(y - c[1]) < half / 3:
            return
        shift = np.round((np.array([x, y]) - c) / self.res).astype(int)
        for arr, fill in ((self.t_free, NEVER), (self.t_drv, NEVER), (self.t_occ, NEVER),
                          (self.t_hit, NEVER), (self.t_dyn, NEVER), (self.t_mov, NEVER), (self.n_occ, 0.0)):
            rolled = np.roll(arr, (-shift[1], -shift[0]), axis=(0, 1))
            if shift[1] > 0:
                rolled[-shift[1]:, :] = fill
            elif shift[1] < 0:
                rolled[:-shift[1], :] = fill
            if shift[0] > 0:
                rolled[:, -shift[0]:] = fill
            elif shift[0] < 0:
                rolled[:, :-shift[0]] = fill
            arr[:] = rolled
        self.origin = self.origin + shift * self.res

    def on_clear(self, req, resp):
        try:
            T = tf_to_mat(self.tf_buf.lookup_transform(self.frame, self.base, rclpy.time.Time()))
        except Exception as e:  # noqa: BLE001
            resp.success, resp.message = False, f'no pose: {e}'
            return resp
        if self.origin is None:
            resp.success, resp.message = True, 'map empty'
            return resp
        n = self.n
        cx = self.origin[0] + (np.arange(n) + 0.5) * self.res
        cy = self.origin[1] + (np.arange(n) + 0.5) * self.res
        dx, dy = cx[None, :] - T[0, 2], cy[:, None] - T[1, 2]
        # only cells BEHIND the rover's centre (out of the camera's view, e.g. left from carrying
        # it). Never in front: the floor just ahead of the bumper is the camera's blind zone, so a
        # real obstacle there (a scooter wheel, real rover 2026-12-04) could not be seen again and
        # the rover drove straight back into it after every clear
        behind = dx * T[0, 0] + dy * T[1, 0] < 0.0
        m = (dx ** 2 + dy ** 2 < self.clear_radius ** 2) & behind
        k = int((m & (self.t_occ > NEVER)).sum())
        self.t_occ[m] = NEVER
        self.t_hit[m] = NEVER
        self.n_occ[m] = 0.0
        resp.success, resp.message = True, f'cleared {k} obstacle cells behind the rover within {self.clear_radius:.1f} m'
        self.get_logger().info(resp.message)
        return resp

    def to_cells(self, xy):
        return np.floor((xy - self.origin) / self.res).astype(np.int32)

    def occ_life(self):
        return self.life_of(self.n_occ)

    def life_of(self, n):
        """Lifetime (s) of an obstacle cell confirmed in n frames: 1.5 s per frame while the
        evidence is weak (n < ghost_hits: depth noise must not stick), occ_per_hit after."""
        g = float(self.ghost_hits)
        return np.clip(self.occ_min + 1.5 * np.minimum(n, g) + self.occ_per_hit * np.maximum(n - g, 0.0),
                       self.occ_min, self.occ_max)

    def occupied_now(self, t):
        """Static obstacle cells at time t (before the ghost filter)."""
        return (t - self.t_occ < self.occ_life()) & (self.t_occ >= self.t_free - 0.05) & \
            (self.t_occ >= self.t_drv - 0.05)

    # ------------------------------------------------------------------ inputs
    def mark_free(self, msg, T):
        self.recenter(T[0, 2], T[1, 2])
        if len(msg.polygon.points) < 3:
            return
        pts = np.array([[p.x, p.y, 1.0] for p in msg.polygon.points])
        cells = self.to_cells((pts @ T.T)[:, :2])
        mask = np.zeros((self.n, self.n), np.uint8)
        cv2.fillPoly(mask, [cells.reshape(-1, 1, 2)], 1)
        t = self.t_of(msg.header.stamp)
        # unknown -> free anywhere in the fan, but an OCCUPIED cell is cleared only well inside
        # it (2 cells), so the corner of an obstacle on a bin edge is not erased
        inner = cv2.erode(mask, np.ones((3, 3), np.uint8), iterations=2).astype(bool)
        upd = mask.astype(bool) & (inner | ~self.occupied_now(t))
        self.t_free[upd] = t
        cleared = upd & (self.n_occ > 0) & (self.t_free > self.t_occ)
        self.n_occ[cleared] = 0.0

    def points(self, msg, T):
        raw = np.frombuffer(msg.data, np.uint8).reshape(-1, msg.point_step)
        P = raw[:, :12].copy().view(np.float32).reshape(-1, 3)
        rng = np.hypot(P[:, 0], P[:, 1])
        return P, rng

    def mark_obs(self, msg, T):
        if msg.width * msg.height == 0:
            return
        self.recenter(T[0, 2], T[1, 2])
        P, rng = self.points(msg, T)
        keep = (rng < self.mark_range) & (rng > self.min_mark)
        P, rng = P[keep], rng[keep]
        xy = (np.c_[P[:, :2], np.ones(len(P))] @ T.T)[:, :2]
        c = self.to_cells(xy)
        ok = (c[:, 0] >= 0) & (c[:, 0] < self.n) & (c[:, 1] >= 0) & (c[:, 1] < self.n)
        c, near = c[ok], (rng < 2.5)[ok]
        flat = c[:, 1] * self.n + c[:, 0]
        t = self.t_of(msg.header.stamp)
        # points on a person / animal (disc reported within mover_mask s): not static evidence
        mv = np.abs(t - self.t_mov.ravel()[flat]) < self.mover_mask
        if mv.any():
            flat, near = flat[~mv], near[~mv]
        u, cnt = np.unique(flat, return_counts=True)
        un, cntn = np.unique(flat[near], return_counts=True)
        u = np.union1d(u[cnt >= self.min_far], un[cntn >= self.min_near])
        hit, occ, nocc = self.t_hit.ravel(), self.t_occ.ravel(), self.n_occ.ravel()
        life = self.life_of(nocc[u])
        confirmed = (t - hit[u] <= self.confirm) & (t - hit[u] > 1e-3)
        already = t - occ[u] < life                    # occupied cells just stay refreshed
        upd = u[confirmed | already]
        # evidence: +1 per frame (a stale cell starts again from 1)
        nocc[upd] = np.where(t - occ[upd] < life[confirmed | already], nocc[upd] + 1.0, 1.0)
        np.minimum(nocc, 1000.0, out=nocc)
        occ[upd] = t
        hit[u] = t

    def mark_dyn(self, msg, T, target=None):
        if msg.width * msg.height == 0:
            return
        self.recenter(T[0, 2], T[1, 2])
        P, rng = self.points(msg, T)
        P = P[rng < self.mark_range + 1.0]
        xy = (np.c_[P[:, :2], np.ones(len(P))] @ T.T)[:, :2]
        c = self.to_cells(xy)
        ok = (c[:, 0] >= 0) & (c[:, 0] < self.n) & (c[:, 1] >= 0) & (c[:, 1] < self.n)
        c = c[ok]
        if not len(c):
            return
        # the discs are sparse rings: fill each person's disc (dilate the hit cells). The mover
        # mask is dilated more (+-0.2 m) so it also covers the disc centre - where the legs are
        m = np.zeros((self.n, self.n), np.uint8)
        m[c[:, 1], c[:, 0]] = 1
        k = 5 if target is None else 9
        m = cv2.dilate(m, np.ones((k, k), np.uint8)).astype(bool)
        (self.t_dyn if target is None else target)[m] = self.t_of(msg.header.stamp)

    def mark_body(self, now):
        try:
            T = tf_to_mat(self.tf_buf.lookup_transform(self.frame, self.base, rclpy.time.Time()))
        except Exception:  # noqa: BLE001
            return
        self.recenter(T[0, 2], T[1, 2])
        cells = self.to_cells((self.body @ T.T)[:, :2])
        mask = np.zeros((self.n, self.n), np.uint8)
        cv2.fillPoly(mask, [cells.reshape(-1, 1, 2)], 1)
        m = mask.astype(bool)
        self.t_drv[m] = now
        self.n_occ[m] = 0.0
        # the rover's own body is there, so nothing else can be: drop obstacle and person/vehicle
        # cells under it (real rover 2026-12-04: the 0.8 m keep-clear disc of a parked scooter
        # 1.1 m away reached into the body -> "touching" -> the rover refused to move for minutes;
        # real contact is caught by the navigator's stall watchdog, not by the map)
        self.t_occ[m] = NEVER
        self.t_hit[m] = NEVER
        self.t_dyn[m] = NEVER

    # ------------------------------------------------------------------ output
    def publish(self):
        now = self.now()
        self.mark_body(now)
        if self.origin is None:
            return
        occ = self.occupied_now(now)
        # ghost filter: a small blob (<= 4 cells in its 5x5 neighbourhood) with little evidence is
        # depth noise / a stone edge (it would otherwise sit in the blind zone and block every move)
        if occ.any():
            o8 = occ.astype(np.uint8)
            nb = cv2.filter2D(o8, -1, np.ones((5, 5), np.float32), borderType=cv2.BORDER_CONSTANT)
            ghost = occ & (nb <= 4) & (self.n_occ < self.ghost_hits) & (now - self.t_occ >= self.ghost_life)
            occ &= ~ghost
        dyn = now - self.t_dyn < self.dyn_decay
        driven = now - self.t_drv < self.drv_mem
        seen = now - self.t_free < self.free_mem
        blocked = occ | dyn
        data = np.full((self.n, self.n), -1, np.int8)
        data[seen & ~blocked] = 1
        data[driven & ~blocked] = 0
        data[blocked] = 100
        self.pub.publish(self.grid_msg(data))
        if self.pub_mem.get_subscription_count():
            mem = np.zeros((self.n, self.n), np.int8)
            mem[seen] = 30
            mem[driven] = 60
            mem[blocked] = 100
            self.pub_mem.publish(self.grid_msg(mem))

    def grid_msg(self, data):
        m = OccupancyGrid()
        m.header.frame_id = self.frame
        m.header.stamp = self.get_clock().now().to_msg()
        m.info.resolution = self.res
        m.info.width = m.info.height = self.n
        m.info.origin.position.x, m.info.origin.position.y = map(float, self.origin)
        m.info.origin.orientation.w = 1.0
        m.data = array.array('b', data.tobytes())
        return m


def main():
    rclpy.init()
    node = LocalMap()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
