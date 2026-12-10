#!/usr/bin/env python3
"""
pvc_navigator: the PVC rover's local planner + navigator (2026-12-04). Replaces Nav2's
bt_navigator / controller_server (MPPI) / behavior_server in the known-space stack
(launch planner:=reactive, the default); Nav2's planner_server still makes the global path.

Why: on the real runs of 2026-12-03 the rover drove only 12 % of the time around obstacles.
MPPI planned arcs into space the speed governor would not drive into (two different world
models), the recoveries (wait / clear costmap / back up into unknown) did nothing, and MPPI
assumed turns the skid steer cannot make (it turns at most ~0.3 rad/s on the spot and only
gentle arcs, radius > ~3 m, while driving: see rover4ws_hardware/scripts/skid_drive.py).

The "direction arrow" (VFH+ / follow-the-gap on the drivability map), every 0.1 s:
  1. carrot = point `lookahead` m ahead on the global path (Nav2 planner_server, replanned at
     2 Hz on the same /local_map with its long memory, so it already routes around obstacles
     seen earlier, also behind the rover). No path -> the goal itself.
  2. score 72 headings around the rover (5 deg): for each, the straight corridor the WHOLE
     footprint would sweep after turning on the spot to it, through /local_map:
       + free length (occupied cells stop it; unknown is allowed but counts less than known-free)
       - angle to the carrot, - spot-turn angle needed, - change from the last choice (no dithering)
     A heading is feasible if the footprint can rotate to it (either way round) and its
     corridor is at least `min_free` long.
  3. best heading within `drive_angle`: drive a gentle arc toward it (pure pursuit), speed =
     min(v_max, what the rover can stop in within the known-free distance along the arc - the
     governor's rule, what the skid steer can turn at that curvature, goal approach).
     Otherwise: turn on the spot toward it (the turn the rover CAN do), then drive.
  4. nothing feasible: back up along the ground just driven (the map remembers it, so this
     works without a rear camera), then decide again. Nothing at all: wait, abort after
     `blocked_timeout`.
  5. no progress toward the goal for `stuck_time`: back up and choose with a stronger
     preference for unexplored / unvisited headings (local-minimum escape); abort after
     `progress_timeout` without progress.
  Goal inside an obstacle (e.g. at the foot of a step): reaching the end of the planner's path
  (planned to the nearest free spot) within `blocked_goal_tolerance` counts as reached.

Downstream nothing changes: /cmd_vel_nav -> velocity_smoother -> speed_governor -> safety_gate
-> esp32_bridge. The governor uses the same map and rules, so it agrees with the choices here.

Action server: navigate_to_pose (nav2_msgs/NavigateToPose) - goal_manager, go.py, RViz, the
dashboard work unchanged. State: /navigator/state (std_msgs/String, JSON), RViz arrow:
/navigator/arrow.
"""
import json
import math
import threading
import time

import cv2
import numpy as np
import rclpy
from geometry_msgs.msg import Point, PoseStamped, Twist
from nav2_msgs.action import ComputePathToPose, NavigateToPose
from nav_msgs.msg import OccupancyGrid, Odometry, Path
from std_srvs.srv import Trigger
from rclpy.action import ActionClient, ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup, ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import ColorRGBA, Float32MultiArray, String
from tf2_ros import Buffer, TransformListener
from visualization_msgs.msg import Marker, MarkerArray

QOS = QoSProfile(depth=2, reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST)


def wrap(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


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


class Navigator(Node):

    def __init__(self):
        super().__init__('pvc_navigator')
        p = self.declare_parameter
        p('rate', 10.0)
        p('odom_frame', 'odom')
        p('base_frame', 'base_footprint')
        p('replan_period', 0.5)
        p('planner_id', 'GridBased')
        p('lookahead', 1.6)              # m along the global path (carrot of the direction selection)
        p('track_lookahead', 0.9)        # m, pure pursuit on the path (path-tracking mode)
        p('xy_goal_tolerance', 0.40)
        p('blocked_goal_tolerance', 1.0)  # goal in an obstacle: reaching the path end this close is success
        # footprint (34 x 28 in) and the governor's rules
        p('half_length', 0.44)
        p('half_width', 0.36)
        p('body_pad', 0.07)              # a little more than the governor's 0.05 (odometry error)
        p('spin_pad', 0.05)              # governor: 0.03
        p('front_offset', 0.44)
        p('edge_half_width', 0.40)
        p('near_zone', 1.0)              # m ahead of the base: unknown counts as free (blind zone)
        p('a_brake', 0.8)
        p('t_latency', 0.6)
        p('margin', 0.25)
        # motion the skid steer can do (skid_drive.py): gentle arcs while driving, spins on the spot
        p('v_max', 0.5)
        p('v_min', 0.07)                 # below this the drive is not worth it: turn / wait instead
        p('v_reverse', 0.12)
        # sharpest arc while driving and the speed for each curvature: what the bridge's gyro yaw
        # loop + the measured skid model achieve (skid_drive.py, surface gain 0.33-0.39)
        p('kappa_max', 0.75)             # 1/m (radius 1.33 m at 0.18 m/s)
        p('arc_speed_kappa', [0.0, 0.10, 0.20, 0.35, 0.50, 0.75])
        p('arc_speed_v', [0.45, 0.38, 0.33, 0.28, 0.23, 0.18])
        p('w_spin_min', 0.22)            # rad/s - below ~0.18 the spot turn does not break free
        p('w_spin_max', 0.43)            # full thrust on the spot (max_pwm 255)
        p('drive_angle', 0.45)           # rad (26 deg): within this, drive an arc; beyond, turn first
        p('aligned_angle', 0.12)         # rad (7 deg): a spot turn ends here
        # direction scoring
        p('heading_step_deg', 5.0)
        p('scan_range', 3.0)             # m, corridor length scored per heading
        p('min_free', 0.7)               # m, a heading needs at least this free corridor
        p('w_goal', 1.0)                 # per rad off the carrot
        p('w_turn', 0.25)                # per rad of spot turn
        p('w_free', 0.5)                 # per m of free corridor (to scan_range)
        p('w_known', 0.25)               # per m of KNOWN-free corridor (vs unknown)
        p('w_hyst', 0.35)                # per rad away from the last chosen heading
        p('w_visited', 0.6)              # escape mode: per m of corridor over ground already driven
        # timing
        p('stuck_time', 20.0)            # s without 0.3 m progress -> escape manoeuvre
        p('progress_timeout', 90.0)      # s without progress -> abort
        p('blocked_timeout', 25.0)       # s with no possible motion at all -> abort
        p('max_backups_without_progress', 3)
        p('turn_timeout', 30.0)
        p('backup_distance', 0.45)
        p('reverse_unknown', 0.25)       # m of UNKNOWN ground (no rear camera) a back-up may cross; driven
        #                                  and seen-free ground always, obstacles never (2026-12-04: 'driven
        #                                  only' left the rover pinned in front of obstacles after a turn)
        p('map_timeout', 1.0)
        gp = lambda n: self.get_parameter(n).value  # noqa: E731
        self.P = {n: gp(n) for n in (
            'lookahead', 'track_lookahead', 'xy_goal_tolerance', 'blocked_goal_tolerance', 'front_offset', 'edge_half_width',
            'near_zone', 'a_brake', 't_latency', 'margin', 'v_max', 'v_min', 'v_reverse', 'kappa_max',
            'w_spin_min', 'w_spin_max', 'drive_angle', 'aligned_angle', 'scan_range', 'min_free',
            'w_goal', 'w_turn', 'w_free', 'w_known', 'w_hyst', 'w_visited', 'stuck_time',
            'progress_timeout', 'blocked_timeout', 'backup_distance', 'map_timeout', 'replan_period',
            'reverse_unknown', 'max_backups_without_progress', 'turn_timeout')}
        self.arc_k, self.arc_v = list(gp('arc_speed_kappa')), list(gp('arc_speed_v'))
        self.odom, self.base, self.planner_id = gp('odom_frame'), gp('base_frame'), gp('planner_id')
        self.dt = 1.0 / gp('rate')

        def outline(pad):
            hl, hw = gp('half_length') + pad, gp('half_width') + pad
            n_l, n_w = int(2 * hl / 0.08) + 1, int(2 * hw / 0.08) + 1
            xs, ys = np.linspace(-hl, hl, n_l), np.linspace(-hw, hw, n_w)
            return np.vstack([np.c_[xs, np.full(n_l, hw)], np.c_[xs, np.full(n_l, -hw)],
                              np.c_[np.full(n_w, hl), ys], np.c_[np.full(n_w, -hl), ys]])
        self.outline_pad = outline(gp('body_pad'))
        self.outline_spin_pad = outline(gp('spin_pad'))
        self.outline_bare = outline(0.02)       # used only while already touching the padding
        self.outline, self.outline_spin = self.outline_pad, self.outline_spin_pad
        hw = self.P['edge_half_width']
        self.edge_lat = np.linspace(-hw, hw, max(3, int(2 * hw / 0.1) + 1))
        # reversing over driven ground: the driven strip is exactly the body width
        self.rear_lat = np.linspace(-gp('half_width') + 0.03, gp('half_width') - 0.03, 7)
        step = math.radians(gp('heading_step_deg'))
        self.headings = np.arange(-math.pi, math.pi - 1e-6, step)
        self.ray_s = np.arange(0.0, self.P['scan_range'] + 1e-6, 0.1)
        self.kappas = np.linspace(-self.P['kappa_max'], self.P['kappa_max'], 13)

        self.cb = ReentrantCallbackGroup()
        self.ctl_cb = MutuallyExclusiveCallbackGroup()
        self.grid = None
        self.tf_buf = Buffer()
        self.tf_l = TransformListener(self.tf_buf, self)
        self.create_subscription(OccupancyGrid, '/local_map', self.on_map, QOS, callback_group=self.cb)
        # motion watchdog: what reaches the motors vs what the rover does (gyro yaw rate in the EKF)
        self.motor_cmd, self.meas = (0.0, 0.0), (0.0, 0.0)
        self.create_subscription(Twist, '/cmd_vel', lambda m: setattr(self, 'motor_cmd', (m.linear.x, m.angular.z)),
                                 10, callback_group=self.cb)
        # what the bridge REALLY sent (PWM) and the gyro it read: [v, w, gyro, integ, pwm_l, pwm_r, gyro_fresh]
        self.drive_state, self.drive_t = None, 0.0
        self.create_subscription(Float32MultiArray, '/rover/drive_state',
                                 lambda m: (setattr(self, 'drive_state', list(m.data)),
                                            setattr(self, 'drive_t', time.time())), 10, callback_group=self.cb)
        self.create_subscription(Odometry, '/odometry/filtered',
                                 lambda m: setattr(self, 'meas', (m.twist.twist.linear.x, m.twist.twist.angular.z)),
                                 QOS, callback_group=self.cb)
        self.t_nomove = None
        # the watchdog judges the motors only while the ESP32 link is up (a dropped link is not
        # "stuck": real rover 2026-12-04, the dashboard was stealing the ESP32 connection)
        self.link_ok_since, self.link_seen = None, False
        self.create_subscription(String, '/rover/link', self.on_link, 10, callback_group=self.cb)
        self.spin_block = {1.0: 0.0, -1.0: 0.0}   # spin direction -> blocked until (contact)
        self.clear_cli = self.create_client(Trigger, '/local_map/clear_around', callback_group=self.cb)
        self.t_clear, self.clear_wait_until = 0.0, 0.0
        self.body_xy, self.body_view = (0.0, 0.0), None
        self.tabu_h, self.tabu_until = 0.0, 0.0
        self.pub_cmd = self.create_publisher(Twist, 'cmd_vel', 10)
        self.pub_state = self.create_publisher(String, '/navigator/state', 10)
        # the path actually followed (committed) - the speed governor sweeps this one
        self.pub_path = self.create_publisher(Path, '/navigator/path', 2)
        self.pub_mk = self.create_publisher(MarkerArray, '/navigator/arrow', 2)
        # 2026-12-09: every direction / arc the selection considered and the one it chose, for
        # run_recorder (videos for analysis) and RViz ("candidates", like MPPI's sampled rollouts)
        self.pub_cand = self.create_publisher(String, '/navigator/candidates', 5)
        self.pub_cand_mk = self.create_publisher(MarkerArray, '/navigator/candidates_markers', 2)
        self.cand, self.arcs_eval, self.chosen_arc, self.last_carrot = None, [], None, None
        self.planner = ActionClient(self, ComputePathToPose, 'compute_path_to_pose', callback_group=self.cb)
        self.server = ActionServer(self, NavigateToPose, 'navigate_to_pose', self.execute,
                                   goal_callback=lambda g: GoalResponse.ACCEPT,
                                   handle_accepted_callback=self.on_accepted,
                                   cancel_callback=lambda g: CancelResponse.ACCEPT,
                                   callback_group=self.cb)
        self.lock = threading.Lock()
        self.goal = None              # PoseStamped (any frame, usually map)
        self.goal_handle = None
        self.outcome = None           # 'succeeded' | 'aborted: ...'
        self.path = None              # (Nx2 in the planner frame, t received, frame)
        self.plan_busy = False
        self.t_plan = 0.0
        self.reset_episode()
        self.create_timer(self.dt, self.control, callback_group=self.ctl_cb)
        self.get_logger().info('pvc_navigator ready: reactive direction selection on /local_map, '
                               'global path from planner_server')

    def reset_episode(self):
        now = time.time()
        self.mode = 'IDLE'
        self.heading_abs = None       # last chosen heading (odom yaw)
        self.tabu_until = 0.0
        self.spin_target = None       # odom yaw of the current spot turn
        self.spin_dir = 0.0
        self.backup_from = None       # (x, y) where the current back-up started
        self.backup_reason = ''
        self.best_d = float('inf')
        self.t_progress = now
        self.next_escape = now
        self.backups_without_progress = 0
        self.backup_deadline = 0.0
        self.turn_started = now
        self.spin_remaining = 0.0
        self.t_blocked = None
        self.escape_until = 0.0
        self.n_recoveries = 0
        self.t_start = now
        self.t_wait_unknown = None
        self.last_cmd = (0.0, 0.0)
        self.info = {}
        self.t_turn_end = 0.0
        self.spun, self.last_yaw = 0.0, 0.0
        self.kappa_prev = 0.0
        self.turn_src = 'vfh'
        self.path_off_until = 0.0

    # ------------------------------------------------------------------ inputs
    def on_map(self, msg):
        data = np.frombuffer(msg.data, np.int8).reshape(msg.info.height, msg.info.width)
        self.grid = (data, np.array([msg.info.origin.position.x, msg.info.origin.position.y]),
                     msg.info.resolution, msg.header.frame_id, time.time(),
                     shadow_mask(data, msg.info.resolution))

    def tf2d(self, target, source):
        try:
            tf = self.tf_buf.lookup_transform(target, source, rclpy.time.Time())
        except Exception:  # noqa: BLE001
            return None
        t = tf.transform.translation
        return t.x, t.y, yaw_of(tf.transform.rotation)

    @staticmethod
    def apply(T, x, y):
        c, s = math.cos(T[2]), math.sin(T[2])
        return T[0] + c * x - s * y, T[1] + s * x + c * y

    # ------------------------------------------------------------------ action server
    def on_accepted(self, gh):
        with self.lock:
            if self.goal_handle is not None and self.goal_handle.is_active:
                self.outcome = 'preempted'
        gh.execute()

    def execute(self, gh):
        # wait for a previous goal to finish (preemption)
        t0 = time.time()
        while self.goal_handle is not None and self.goal_handle.is_active and time.time() - t0 < 2.0:
            time.sleep(0.05)
        with self.lock:
            self.goal = gh.request.pose
            self.goal_handle = gh
            self.outcome = None
            self.path = None
            self.reset_episode()
            self.mode = 'START'
            self.t_clear = 0.0
        self.request_clear('new goal')
        g = self.goal.pose.position
        self.get_logger().info(f'goal ({g.x:.2f}, {g.y:.2f}) in {self.goal.header.frame_id}')
        fb = NavigateToPose.Feedback()
        while rclpy.ok():
            time.sleep(0.1)
            with self.lock:
                outcome = self.outcome
            if gh.is_cancel_requested:
                self.finish()
                gh.canceled()
                self.get_logger().info('goal canceled')
                return NavigateToPose.Result()
            if outcome is not None:
                self.finish()
                if outcome == 'succeeded':
                    gh.succeed()
                elif outcome == 'preempted':
                    gh.abort()
                else:
                    gh.abort()
                self.get_logger().info(f'goal {outcome} after {time.time() - t0:.1f} s')
                return NavigateToPose.Result()
            fb.navigation_time.sec = int(time.time() - t0)
            fb.distance_remaining = float(self.info.get('d_goal', 0.0))
            fb.number_of_recoveries = int(self.n_recoveries)
            try:
                gh.publish_feedback(fb)
            except Exception:  # noqa: BLE001
                pass
        return NavigateToPose.Result()

    def finish(self):
        with self.lock:
            self.goal = None
            self.mode = 'IDLE'
        self.pub_cmd.publish(Twist())

    # ------------------------------------------------------------------ global path
    def request_plan(self):
        if self.plan_busy or self.goal is None or time.time() - self.t_plan < self.P['replan_period']:
            return
        if not self.planner.server_is_ready():
            return
        self.plan_busy, self.t_plan = True, time.time()
        g = ComputePathToPose.Goal()
        g.goal = self.goal
        g.goal.header.stamp = rclpy.time.Time().to_msg()
        g.planner_id = self.planner_id
        g.use_start = False
        fut = self.planner.send_goal_async(g)
        fut.add_done_callback(self.on_plan_accepted)

    def on_plan_accepted(self, fut):
        gh = fut.result()
        if gh is None or not gh.accepted:
            self.plan_busy = False
            return
        gh.get_result_async().add_done_callback(self.on_plan_result)

    def on_plan_result(self, fut):
        self.plan_busy = False
        try:
            res = fut.result().result
        except Exception:  # noqa: BLE001
            return
        if res is None or len(res.path.poses) < 2:
            return
        frame = res.path.header.frame_id or 'map'
        # kept in the planner's frame (map) and moved into odom at every use: odom drifts
        xy = np.array([(ps.pose.position.x, ps.pose.position.y) for ps in res.path.poses])
        # commitment: Smac flips between the two sides of an obstacle from one replan to the next
        # as the map fills in (sim 2026-12-04: carrot bearing -27, +23, -66, +19 deg -> zigzag and
        # reversed spot turns). Keep the current path while it is clear, ends at the same place
        # and the new one is not clearly shorter.
        old = self.path
        if old is not None and time.time() - old[1] < 4.0 and self.grid is not None and old[2] == frame:
            pose = self.tf2d(frame, self.base)
            T = self.tf2d(self.grid[3], frame)
            if pose is not None and T is not None:
                rem_old = self.remaining(old[0], pose)
                rem_new = self.remaining(xy, pose)
                same_end = math.hypot(*(old[0][-1] - xy[-1])) < 0.5
                if same_end and len(rem_old) > 1 and self.path_clear(self.to_frame(T, rem_old)) and \
                        self.length(rem_new) > 0.8 * self.length(rem_old) - 0.2:
                    self.path = (old[0], time.time(), frame)
                    self.publish_path()
                    return
        self.path = (xy, time.time(), frame)
        self.publish_path()

    @staticmethod
    def to_frame(T, xy):
        c, s = math.cos(T[2]), math.sin(T[2])
        return np.c_[T[0] + c * xy[:, 0] - s * xy[:, 1], T[1] + s * xy[:, 0] + c * xy[:, 1]]

    def path_in(self, frame):
        """The committed path (Nx2) in `frame`, or None."""
        if self.path is None:
            return None
        T = self.tf2d(frame, self.path[2])
        return None if T is None else self.to_frame(T, self.path[0])

    @staticmethod
    def remaining(xy, pose):
        i0 = int(np.argmin(np.hypot(xy[:, 0] - pose[0], xy[:, 1] - pose[1])))
        return xy[i0:]

    @staticmethod
    def length(xy):
        return float(np.sum(np.hypot(np.diff(xy[:, 0]), np.diff(xy[:, 1])))) if len(xy) > 1 else 0.0

    def path_clear(self, xy, horizon=4.0, half=0.3):
        """No occupied cell on the first `horizon` m of the path within +-half m of it."""
        seg = np.hypot(np.diff(xy[:, 0]), np.diff(xy[:, 1]))
        acc = np.concatenate([[0.0], np.cumsum(seg)])
        s = np.arange(0.0, min(horizon, acc[-1]) + 1e-6, 0.1)
        if len(s) < 2:
            return True
        px, py = np.interp(s, acc, xy[:, 0]), np.interp(s, acc, xy[:, 1])
        th = np.arctan2(np.gradient(py), np.gradient(px))
        lat = np.array([-half, -half / 2, 0.0, half / 2, half])
        wx = px[:, None] - np.sin(th)[:, None] * lat[None]
        wy = py[:, None] + np.cos(th)[:, None] * lat[None]
        return not bool((self.lookup(wx, wy) >= 50).any())

    def publish_path(self):
        if self.path is None or self.grid is None:
            return
        m = Path()
        m.header.frame_id = self.path[2]
        m.header.stamp = self.get_clock().now().to_msg()
        for x, y in self.path[0]:
            ps = PoseStamped()
            ps.header = m.header
            ps.pose.position.x, ps.pose.position.y = float(x), float(y)
            ps.pose.orientation.w = 1.0
            m.poses.append(ps)
        self.pub_path.publish(m)

    # ------------------------------------------------------------------ map queries
    def lookup(self, wx, wy, body=False):
        """Map values at world points; body=True: the footprint grid (with obstacle shadows)."""
        g = self.grid
        data, origin, res = g[0], g[1], g[2]
        if body:
            bd = self.body_view
            data = bd[1] if bd is not None and bd[0] is g else body_grid(g[0], g[1], g[2], g[5], self.body_xy)
        ix = np.floor((wx - origin[0]) / res).astype(np.int32)
        iy = np.floor((wy - origin[1]) / res).astype(np.int32)
        H, W = data.shape
        inside = (ix >= 0) & (ix < W) & (iy >= 0) & (iy < H)
        val = np.full(ix.shape, -1, np.int16)
        val[inside] = data[iy[inside], ix[inside]]
        return val

    def body_world(self, bx, by, th, pose, ol):
        """Footprint outline `ol` at base-frame poses (bx, by, th) -> world xy arrays (K, M)."""
        c, s = np.cos(th)[:, None], np.sin(th)[:, None]
        fx = bx[:, None] + c * ol[None, :, 0] - s * ol[None, :, 1]
        fy = by[:, None] + s * ol[None, :, 0] + c * ol[None, :, 1]
        cw, sw = math.cos(pose[2]), math.sin(pose[2])
        return pose[0] + cw * fx - sw * fy, pose[1] + sw * fx + cw * fy

    def spin_limits(self, pose, max_angle=math.pi):
        """How far (rad) the padded footprint can rotate on the spot to the left / right."""
        out = []
        ang = np.arange(math.radians(5.0), max_angle + 1e-6, math.radians(5.0))
        for sgn in (1.0, -1.0):
            th = sgn * ang
            z = np.zeros_like(th)
            wx, wy = self.body_world(z, z, th, pose, self.outline_spin)
            hit = (self.lookup(wx, wy, True) >= 50).any(axis=1)
            k = np.flatnonzero(hit)
            out.append(float(ang[k[0] - 1]) if len(k) and k[0] > 0 else (0.0 if len(k) else float(max_angle)))
        return out[0], out[1]

    def scan_headings(self, pose):
        """Per heading (relative to the rover): (free length vs occupied, known-free length of the
        front edge, length over driven ground) of the straight corridor after turning to it."""
        H = self.headings
        S = self.ray_s
        # body outline at (s * cos h, s * sin h, h) for every heading h and distance s
        hh, ss = np.meshgrid(H, S, indexing='ij')                  # (nh, ns)
        bx, by, th = (ss * np.cos(hh)).ravel(), (ss * np.sin(hh)).ravel(), hh.ravel()
        wx, wy = self.body_world(bx, by, th, pose, self.outline)
        occ = (self.lookup(wx, wy, True) >= 50).any(axis=1).reshape(len(H), len(S))
        # front edge (leading 0.86 m line) for the known-free length
        e = self.P['front_offset']
        lat = self.edge_lat
        ex = bx[:, None] + np.cos(th)[:, None] * e - np.sin(th)[:, None] * lat[None]
        ey = by[:, None] + np.sin(th)[:, None] * e + np.cos(th)[:, None] * lat[None]
        cw, sw = math.cos(pose[2]), math.sin(pose[2])
        val = self.lookup(pose[0] + cw * ex - sw * ey, pose[1] + sw * ex + cw * ey)
        unk = (val < 0).any(axis=1).reshape(len(H), len(S))
        ahead = (S + e)[None, :]
        unk = unk & (ahead > self.P['near_zone'])

        def first(mask):
            idx = np.where(mask.any(axis=1), mask.argmax(axis=1), len(S))
            return np.where(idx < len(S), S[np.minimum(idx, len(S) - 1)], S[-1] + 0.1)
        f_occ = first(occ)
        f_known = np.minimum(first(unk | occ), f_occ)
        return f_occ, f_known

    def arc(self, kappa, s_max, direction=1.0):
        s = np.arange(0.0, s_max + 1e-6, 0.05) * direction
        if abs(kappa) < 1e-4:
            return s, np.zeros_like(s), np.zeros_like(s)
        th = kappa * s
        return np.sin(th) / kappa, (1 - np.cos(th)) / kappa, th

    def free_along(self, bx, by, th, pose, direction=1.0):
        """Governor's rule: distance until the footprint touches an occupied cell or the leading
        edge reaches an unknown cell outside the near zone (no near zone when reversing)."""
        wx, wy = self.body_world(bx, by, th, pose, self.outline)
        occ = (self.lookup(wx, wy, True) >= 50).any(axis=1)
        e = self.P['front_offset'] * direction
        lat = self.edge_lat if direction > 0 else self.rear_lat
        ex = bx[:, None] + np.cos(th)[:, None] * e - np.sin(th)[:, None] * lat[None]
        ey = by[:, None] + np.sin(th)[:, None] * e + np.cos(th)[:, None] * lat[None]
        cw, sw = math.cos(pose[2]), math.sin(pose[2])
        val = self.lookup(pose[0] + cw * ex - sw * ey, pose[1] + sw * ex + cw * ey)
        s = np.abs(np.hypot(bx, by))
        near = self.P['near_zone'] if direction > 0 else self.P['reverse_unknown']
        unk = (val < 0).any(axis=1) & ((s + (abs(e) if direction > 0 else 0.0)) > near)
        bad = np.flatnonzero(occ | (val >= 50).any(axis=1) | unk)
        if len(bad) == 0:
            return float(s[-1])
        return float(s[bad[0]] - 0.05) if bad[0] > 0 else 0.0

    def obstacle_near(self, xy, r):
        a = np.linspace(0, 2 * math.pi, 24, endpoint=False)
        rr = np.arange(0.1, r + 1e-6, 0.1)
        wx = xy[0] + np.outer(rr, np.cos(a)).ravel()
        wy = xy[1] + np.outer(rr, np.sin(a)).ravel()
        return bool((self.lookup(np.r_[xy[0], wx], np.r_[xy[1], wy]) >= 50).any())

    def v_safe(self, s_free):
        a, tl = self.P['a_brake'], self.P['t_latency']
        d = max(0.0, s_free - self.P['margin'])
        return a * (-tl + math.sqrt(tl * tl + 2.0 * d / a))

    # ------------------------------------------------------------------ carrot
    def carrot(self, pose, goal_xy):
        """(carrot xy, path end xy or None) in odom."""
        if self.path is None or time.time() - self.path[1] > 4.0:
            return goal_xy, None
        xy = self.path_in(self.grid[3])
        if xy is None:
            return goal_xy, None
        d = np.hypot(xy[:, 0] - pose[0], xy[:, 1] - pose[1])
        i0 = int(np.argmin(d))
        if d[i0] > 1.5:                       # the rover is far off the path: steer to the goal
            return goal_xy, tuple(xy[-1])
        seg = np.hypot(np.diff(xy[i0:, 0]), np.diff(xy[i0:, 1]))
        acc = np.concatenate([[0.0], np.cumsum(seg)])
        k = int(np.searchsorted(acc, self.P['lookahead']))
        k = min(i0 + k, len(xy) - 1)
        return tuple(xy[k]), tuple(xy[-1])

    # ------------------------------------------------------------------ control loop
    def control(self):
        if self.goal is None:
            return
        self.request_plan()
        try:
            cmd, info = self.decide()
        except Exception as e:  # noqa: BLE001
            self.get_logger().error(f'decide() failed: {e!r}', throttle_duration_sec=2.0)
            cmd, info = (0.0, 0.0), {'mode': 'ERROR'}
        if self.goal is None:
            return
        # A recovery may abort inside decide(); do not send one last nonzero command.
        if self.outcome is not None:
            cmd = (0.0, 0.0)
        tw = Twist()
        tw.linear.x, tw.angular.z = float(cmd[0]), float(cmd[1])
        self.pub_cmd.publish(tw)
        self.last_cmd = cmd
        info.update(v=round(cmd[0], 3), w=round(cmd[1], 3), mode=self.mode,
                    t=round(time.time() - self.t_start, 1), recoveries=self.n_recoveries)
        self.info = info
        self.pub_state.publish(String(data=json.dumps(info)))
        try:
            self.publish_candidates(info)
        except Exception as e:  # noqa: BLE001 - visualisation must never stop the rover
            self.get_logger().warn(f'candidates: {e!r}', throttle_duration_sec=10.0)

    def set_outcome(self, outcome):
        with self.lock:
            if self.outcome is None:
                self.outcome = outcome

    def decide(self):
        P = self.P
        now = time.time()
        self.cand, self.arcs_eval, self.chosen_arc = None, [], None
        if self.outcome is not None:
            return (0.0, 0.0), {'why': self.outcome}
        # Missing maps/TF must not bypass the hard no-progress deadline.
        if now - self.t_progress > P['progress_timeout']:
            self.set_outcome('aborted: no progress')
            return (0.0, 0.0), {'why': 'no progress'}
        if self.grid is None or now - self.grid[4] > P['map_timeout']:
            return (0.0, 0.0), {'why': 'no map'}
        # 2026-12-09: motor link down (ESP32 power cut / reboot): nothing we command happens, so do
        # not count it as "stuck" (backups, escapes, abort) - hold and wait for it to come back
        if self.link_seen and self.link_ok_since is None:
            self.t_progress = now
            self.mode = 'WAIT'
            self.get_logger().warn('motor link (ESP32) down - waiting for it, check the rover power',
                                   throttle_duration_sec=3.0)
            return (0.0, 0.0), {'why': 'ESP32 link down: waiting (check power)'}
        pose = self.tf2d(self.grid[3], self.base)
        T_go = self.tf2d(self.grid[3], self.goal.header.frame_id or 'map')
        if pose is None or T_go is None:
            return (0.0, 0.0), {'why': 'no tf'}
        g = self.grid
        self.body_xy = (pose[0], pose[1])
        self.body_view = (g, body_grid(g[0], g[1], g[2], g[5], self.body_xy))
        gp = self.goal.pose.position
        goal_xy = self.apply(T_go, gp.x, gp.y)
        d_goal = math.hypot(goal_xy[0] - pose[0], goal_xy[1] - pose[1])
        info = {'d_goal': round(d_goal, 2)}

        # ---- reached?
        if d_goal <= P['xy_goal_tolerance']:
            self.set_outcome('succeeded')
            return (0.0, 0.0), info
        carrot, path_end = self.carrot(pose, goal_xy)
        self.last_carrot = (pose, carrot, goal_xy)
        if getattr(self, 'path', None) is None and now - self.t_start > 5.0:
            # 2026-12-09: no A* path at all - steering straight at the goal. Say so (Nav2 bringup
            # stuck 04:16: planner_server never activated, nothing showed why)
            info['path'] = 'NONE: no global path from planner_server (not active?) - steering at the goal'
            self.get_logger().warn('no global path from planner_server after 5 s (is it active? '
                                   'lifecycle_guard log) - steering straight at the goal', throttle_duration_sec=10.0)
        if path_end is not None:
            end_off = math.hypot(path_end[0] - goal_xy[0], path_end[1] - goal_xy[1])
            at_end = math.hypot(path_end[0] - pose[0], path_end[1] - pose[1]) <= P['xy_goal_tolerance']
            if end_off > 0.15 and at_end and d_goal <= P['blocked_goal_tolerance'] and \
                    self.obstacle_near(goal_xy, 0.75):
                self.get_logger().info(f'goal is inside an obstacle: stopped {d_goal:.2f} m from it, '
                                       'at the nearest free spot')
                self.set_outcome('succeeded')
                return (0.0, 0.0), info

        # ---- progress bookkeeping
        if d_goal < self.best_d - 0.3:
            self.best_d, self.t_progress = d_goal, now
            self.backups_without_progress = 0
        if now - self.t_progress > P['stuck_time'] and self.mode != 'BACKUP' and now >= self.next_escape:
            self.get_logger().warn(f'no progress for {now - self.t_progress:.0f} s: escape manoeuvre')
            self.escape_until = now + 12.0
            self.next_escape = now + 12.0
            # Recovery scheduling is separate from actual goal progress.
            self.start_backup(pose, 'stuck')
            if self.outcome is not None:
                return (0.0, 0.0), dict(info, why=self.outcome)

        # ---- motion watchdog: commanded to the motors but nothing happens for 2.5 s = contact
        # with something the map does not show (or stuck): try the other manoeuvre
        cv, cw = self.motor_cmd
        mv, mw = self.meas
        spinning = abs(cv) < 0.03 and abs(cw) >= 0.15
        link_ok = not self.link_seen or (self.link_ok_since is not None and now - self.link_ok_since > 1.0)
        # judge only what really reached the motors, with a live gyro (2026-12-04: the gyro was dead
        # after an ESP32 reset and the governor had zeroed a back-up -> "does not move" -> both
        # turns and reversing banned -> the rover just waited)
        ds = self.drive_state if now - self.drive_t < 0.3 else None
        if ds is not None:
            pwm_on = abs(ds[4]) >= 100 and abs(ds[5]) >= 100
            gyro_ok = ds[6] > 0.5
            spinning = pwm_on and ds[4] * ds[5] < 0
            stalled = link_ok and pwm_on and gyro_ok and abs(ds[2]) < 0.04 and (
                spinning or (abs(mv) < 0.25 * max(abs(cv), 0.08)))
            if abs(cv) < 0.03 and not spinning:
                stalled = False
        else:
            stalled = link_ok and ((spinning and abs(mw) < 0.04) or (abs(cv) >= 0.08 and abs(mv) < 0.25 * abs(cv) and abs(mw) < 0.04))
        if stalled:
            self.t_nomove = self.t_nomove or now
        else:
            self.t_nomove = None
        if self.t_nomove is not None and now - self.t_nomove > 2.5:
            self.t_nomove = None
            self.n_recoveries += 1
            if spinning:
                d = 1.0 if cw > 0 else -1.0
                self.spin_block[d] = now + 6.0
                self.get_logger().warn(f'spot turn {"left" if d > 0 else "right"} does not move the rover: '
                                       'blocked for 6 s, trying the other way')
                self.mode, self.spin_target = 'CHOOSE', None
            elif cv > 0:
                self.get_logger().warn('driving forward does not move the rover: backing up')
                self.start_backup(pose, 'stalled forward')
            else:
                self.get_logger().warn('reversing does not move the rover: stop backing up')
                self.mode, self.backup_from = 'CHOOSE', None

        # ---- back-up in progress
        if self.mode == 'BACKUP':
            cmd = self.backup_step(pose)
            if cmd is not None:
                info['why'] = self.backup_reason
                return cmd, info
            self.mode = 'CHOOSE'

        # already inside the padding of an obstacle (squeezed through a gap): judge moves with the
        # bare footprint this cycle, otherwise every move - also the one out - looks blocked
        z = np.zeros(1)
        wx, wy = self.body_world(z, z, z, pose, self.outline_pad)
        if (self.lookup(wx, wy, True) >= 50).any():
            self.outline, self.outline_spin = self.outline_bare, self.outline_bare
            # (was 'off (touching)': read as a collision, but it only means a MAP cell is inside the
            # 7 cm safety margin - usually a stale / ghost cell, see local_map_node 2026-12-09)
            info['padding'] = 'off: map obstacle within 7 cm of the body'
        else:
            self.outline, self.outline_spin = self.outline_pad, self.outline_spin_pad
        alpha = wrap(math.atan2(carrot[1] - pose[1], carrot[0] - pose[0]) - pose[2])
        info['alpha'] = round(math.degrees(alpha))
        f_occ, f_known = self.scan_headings(pose)
        left_max, right_max = self.spin_limits(pose)
        if now < self.spin_block[1.0]:
            left_max = 0.0
        if now < self.spin_block[-1.0]:
            right_max = 0.0
        H = self.headings
        reach, turn, score, feasible = self.score_headings(pose, alpha, f_occ, f_known, left_max, right_max, d_goal, now)
        self.cand = dict(f=f_occ, fk=f_known, score=score, feas=feasible)
        # ---- 1st choice: follow the planned path itself while it is clear for the body (it was
        # planned on the same map with the rover's inscribed radius, so it threads gaps that no
        # straight corridor from here fits through - sim 'lane' 2026-12-04)
        # path tracking does not interrupt a turn / drive the direction selection has started,
        # and stays off for 6 s after it failed (the two used to undo each other's turns)
        vfh_turning = self.mode == 'TURN' and self.turn_src == 'vfh'
        vfh_driving = self.mode == 'DRIVE' and self.turn_src == 'vfh'
        cmd = None
        if now >= self.path_off_until and not vfh_turning:
            cmd = self.track_path(pose, d_goal, left_max, right_max, info, now, may_turn=not vfh_driving)
            if cmd is None and info.get('path') == 'tracking':
                self.path_off_until = now + 6.0
        if cmd is not None:
            self.turn_src = 'path'
            return cmd, info
        if self.turn_src == 'path':
            self.mode, self.spin_target = 'CHOOSE', None
        self.turn_src = 'vfh'
        if not feasible.any():
            return self.no_way(pose, info, left_max, right_max)
        self.t_blocked = None
        info.update(spin_l=round(math.degrees(left_max)), spin_r=round(math.degrees(right_max)))

        # ---- spot turn in progress: keep its target (no dithering) while that direction stays
        # feasible and nearly as good as the best one; never more than 270 deg in one turn
        if self.mode == 'TURN' and self.spin_target is not None and self.turn_src == 'vfh':
            rem = wrap(self.spin_target - pose[2])
            kt = int(np.argmin(np.abs(np.vectorize(wrap)(H - rem))))
            best = float(np.max(np.where(feasible, score, -1e9)))
            turn_state = self.turn_step(pose, now)
            # Stop after crossing the committed target, even if one sample skips the tolerance.
            keep = feasible[kt] and score[kt] >= best - 1.5 and turn_state == 'turning'
            lim = left_max if self.spin_dir > 0 else right_max
            if keep and abs(rem) > P['aligned_angle'] and lim >= math.radians(5.0) - 1e-6:
                w = self.spin_dir * min(P['w_spin_max'], max(P['w_spin_min'], 0.9 * abs(rem)))
                info.update(h=round(math.degrees(rem)), f=round(float(f_occ[kt]), 2),
                            fk=round(float(f_known[kt]), 2), why='turning to the free direction')
                self.publish_arrow(pose, rem, float(f_occ[kt]), carrot)
                return (0.0, w), info
            self.mode = 'CHOOSE'
            self.spin_target = None
            if turn_state == 'complete':
                self.t_turn_end = now
                return (0.0, 0.0), dict(info, why='turn complete: reassessing')
            if turn_state == 'expired':
                self.path_off_until = now + 6.0
                return (0.0, 0.0), dict(info, why='turn limit: reassessing')

        # ---- headings in order of score: drive an arc toward the first drivable one, or turn
        # on the spot toward the first one that needs a turn
        order = [int(k) for k in np.argsort(-np.where(feasible, score, -1e9)) if feasible[k]][:8]
        just_turned = now - self.t_turn_end < 1.2
        for k in order:
            h = float(H[k])
            info.update(h=round(math.degrees(h)), f=round(float(f_occ[k]), 2), fk=round(float(f_known[k]), 2))
            if abs(h) > P['drive_angle']:
                self.publish_arrow(pose, h, float(f_occ[k]), carrot)
                return self.start_turn(pose, h, left_max, right_max), dict(info, why='turning to the free direction')
            drive = self.best_arc(pose, h if abs(wrap(h - alpha)) > math.radians(3) else alpha, d_goal)
            if drive is not None:
                v, kappa, s_free = drive
                self.mode = 'DRIVE'
                self.heading_abs = wrap(pose[2] + h)
                self.kappa_prev = kappa
                self.publish_arrow(pose, h, float(f_occ[k]), carrot)
                info.update(kappa=round(kappa, 2), s_free=round(s_free, 2), why='driving')
                return (v, v * kappa), info
            if just_turned and f_occ[k] >= P['min_free']:
                # the camera needs ~0.6 s to see the direction it just turned to
                self.publish_arrow(pose, h, float(f_occ[k]), carrot)
                return (0.0, 0.0), dict(info, why='waiting for the camera to see the new direction')
        # nothing drivable in front and nothing worth turning to: look around / back up
        if self.start_backup(pose, 'no drivable arc'):
            cmd = self.backup_step(pose)
            if cmd is not None:
                return cmd, dict(info, why='no drivable arc: backing up')
        k = order[0]
        h = float(H[k])
        if abs(h) > math.radians(10):
            return self.start_turn(pose, h, left_max, right_max), dict(info, why='no drivable arc: turning')
        return self.no_way(pose, info, left_max, right_max)

    def score_headings(self, pose, alpha, f_occ, f_known, left_max, right_max, d_goal, now):
        """Direction selection score of every heading (VFH+ style). -> reach, turn, score, feasible"""
        P = self.P
        H = self.headings
        reach = ((H >= 0) & (H <= left_max + 1e-6)) | ((H <= 0) & (-H <= right_max + 1e-6)) | \
            ((H > 0) & (2 * math.pi - H <= right_max + 1e-6)) | ((H < 0) & (2 * math.pi + H <= left_max + 1e-6))
        turn = np.where((H >= 0) & (H <= left_max + 1e-6), H,
                        np.where((H <= 0) & (-H <= right_max + 1e-6), -H, 2 * math.pi - np.abs(H)))
        cap = P['scan_range']
        score = (-P['w_goal'] * np.abs(np.vectorize(wrap)(H - alpha))
                 - P['w_turn'] * np.abs(turn)
                 + P['w_free'] * np.minimum(f_occ, cap)
                 + P['w_known'] * np.minimum(f_known, cap))
        if self.heading_abs is not None:
            score -= P['w_hyst'] * np.abs(np.vectorize(wrap)(H + pose[2] - self.heading_abs))
        if now < self.escape_until:
            # local-minimum escape: prefer headings away from the way we came (driven ground)
            score += P['w_visited'] * self.unvisited_bonus(pose)
        if now < self.tabu_until:
            # just backed out of a dead end: do not drive straight back into it (2026-12-04: the
            # hysteresis pulled the rover back to the same scooter wheel again and again)
            off = np.abs(np.vectorize(wrap)(H + pose[2] - self.tabu_h))
            score -= 2.5 * (off < math.radians(35))
        # the corridor must be long enough - unless it leads to the goal itself
        long_enough = (f_occ >= P['min_free']) | (f_occ >= d_goal - 0.2)
        return reach, turn, score, reach & long_enough

    def track_path(self, pose, d_goal, left_max, right_max, info, now, may_turn=True):
        """Pure pursuit on the committed path (short lookahead), turning on the spot first when
        it points far off. None when the path is stale / blocked / far, or the arc is not safe:
        then the direction selection decides."""
        P = self.P
        if self.path is None or time.time() - self.path[1] > 4.0:
            return None
        xy = self.path_in(self.grid[3])
        if xy is None or len(xy) < 2:
            return None
        rem = self.remaining(xy, pose)
        if len(rem) < 2 or math.hypot(rem[0, 0] - pose[0], rem[0, 1] - pose[1]) > 0.5:
            return None
        if not self.path_clear(rem, horizon=2.5, half=0.3):
            info['path'] = 'blocked'
            return None
        seg = np.hypot(np.diff(rem[:, 0]), np.diff(rem[:, 1]))
        acc = np.concatenate([[0.0], np.cumsum(seg)])
        Ld = min(P['track_lookahead'], acc[-1])
        px, py = np.interp(Ld, acc, rem[:, 0]), np.interp(Ld, acc, rem[:, 1])
        if Ld < 0.3:
            px, py = rem[-1]
        e = wrap(math.atan2(py - pose[1], px - pose[0]) - pose[2])
        info.update(path='tracking', h=round(math.degrees(e)))
        self.publish_arrow(pose, e, max(Ld, 0.5), (px, py))
        if self.mode == 'TURN' and self.turn_src == 'path':
            lim = left_max if self.spin_dir > 0 else right_max
            turn_state = self.turn_step(pose, now)
            # Replanning may move the carrot across the rover. Finish the original
            # turn target; never chase a new bearing with the old turn direction.
            info['h'] = round(math.degrees(wrap(self.spin_target - pose[2])))
            if turn_state == 'turning' and lim >= math.radians(5.0) - 1e-6:
                w = self.spin_dir * min(P['w_spin_max'], max(P['w_spin_min'], 0.9 * self.spin_remaining))
                info['why'] = 'turning onto the path'
                return (0.0, w)
            self.mode, self.spin_target = 'CHOOSE', None
            if turn_state == 'complete':
                self.t_turn_end = now
                info['why'] = 'turn complete: reassessing'
                return (0.0, 0.0)
            self.path_off_until = now + 6.0
            return None
        if abs(e) > P['drive_angle'] and not may_turn:
            info['path'] = 'deferred'            # the direction selection is driving: no turn back
            return None
        if abs(e) > P['drive_angle']:
            opts = [(1.0, e, left_max), (-1.0, 2 * math.pi - e, right_max)] if e > 0 else \
                [(-1.0, -e, right_max), (1.0, 2 * math.pi + e, left_max)]
            d = next((dd for dd, ang, lim in opts if ang <= lim + 1e-6), None)
            if d is None:
                return None
            cmd = self.start_turn(pose, e, left_max, right_max)
            self.turn_src = 'path'
            info['why'] = 'turning onto the path'
            return cmd
        kappa = float(np.clip(2.0 * math.sin(e) / max(Ld, 0.3), -P['kappa_max'], P['kappa_max']))
        bx, by, th = self.arc(kappa, 2.0)
        s_free = self.free_along(bx, by, th, pose)
        v_curve = float(np.interp(abs(kappa), self.arc_k, self.arc_v))
        v_goal = math.sqrt(2.0 * 0.5 * max(0.0, d_goal - 0.2)) + 0.1
        v = min(P['v_max'], self.v_safe(s_free), v_curve, v_goal)
        self.chosen_arc = (kappa, s_free, v if v >= P['v_min'] else 0.0, 'path')
        info.update(kappa=round(kappa, 2), s_free=round(s_free, 2))
        if v < P['v_min']:
            if now - self.t_turn_end < 1.2:
                info['why'] = 'waiting for the camera to see the new direction'
                return (0.0, 0.0)
            return None
        self.mode = 'DRIVE'
        self.kappa_prev = kappa
        self.heading_abs = wrap(pose[2] + e)
        info['why'] = 'following the path'
        return (v, v * kappa)

    def start_turn(self, pose, h, left_max, right_max):
        P = self.P
        self.turn_src = 'vfh'
        self.mode = 'TURN'
        self.spin_target = wrap(pose[2] + h)
        self.spun, self.last_yaw = 0.0, pose[2]
        self.turn_started = time.time()
        self.heading_abs = self.spin_target
        if 0 <= h <= left_max + 1e-6:
            self.spin_dir = 1.0
        elif h < 0 and -h <= right_max + 1e-6:
            self.spin_dir = -1.0
        else:
            self.spin_dir = -1.0 if h > 0 else 1.0       # the long way round
        self.spin_remaining = (self.spin_dir * h) % (2 * math.pi)
        return (0.0, self.spin_dir * min(P['w_spin_max'], max(P['w_spin_min'], 0.9 * self.spin_remaining)))

    def turn_step(self, pose, now):
        delta = wrap(pose[2] - self.last_yaw)
        self.last_yaw = pose[2]
        self.spun += abs(delta)
        self.spin_remaining -= self.spin_dir * delta
        if self.spin_remaining <= self.P['aligned_angle']:
            return 'complete'
        if self.spun >= math.radians(270) or now - self.turn_started >= self.P['turn_timeout']:
            return 'expired'
        return 'turning'

    def best_arc(self, pose, aim, d_goal):
        """Among arcs of curvature -kappa_max..kappa_max, the one that best leads toward `aim`
        (relative bearing) with a safe speed >= v_min. -> (v, kappa, s_free) or None."""
        P = self.P
        best, best_cost = None, float('inf')
        for kappa in self.kappas:
            bx, by, th = self.arc(kappa, 2.5)
            s_free = self.free_along(bx, by, th, pose)
            v_curve = float(np.interp(abs(kappa), self.arc_k, self.arc_v))
            v_goal = math.sqrt(2.0 * 0.5 * max(0.0, d_goal - 0.2)) + 0.1
            v = min(P['v_max'], self.v_safe(s_free), v_curve, v_goal)
            self.arcs_eval.append((float(kappa), float(s_free), float(v) if v >= P['v_min'] else 0.0))
            if v < P['v_min']:
                continue
            j = min(len(bx) - 1, int(min(s_free, 1.5, max(d_goal, 0.5)) / 0.05))
            lead = math.atan2(by[j], bx[j]) if j > 0 else 0.0
            cost = abs(wrap(lead - aim)) * 2.0 - 0.15 * min(s_free, 2.5) + 0.4 * abs(kappa - self.kappa_prev) \
                - 0.3 * v
            if cost < best_cost:
                best, best_cost = (v, kappa, s_free), cost
        if best is not None:
            self.chosen_arc = (float(best[1]), float(best[2]), float(best[0]), 'vfh')
        return best

    def unvisited_bonus(self, pose):
        """Per heading: m of the corridor (first 2 m) NOT over ground the rover has been on
        recently (approximated by the robot's own recent poses)."""
        hist = getattr(self, 'trail', None)
        if not hist:
            return np.zeros(len(self.headings))
        tr = np.array(hist)
        out = np.zeros(len(self.headings))
        for i, h in enumerate(self.headings):
            a = pose[2] + h
            pts = np.c_[pose[0] + np.cos(a) * np.arange(0.5, 2.01, 0.5), pose[1] + np.sin(a) * np.arange(0.5, 2.01, 0.5)]
            d = np.hypot(pts[:, None, 0] - tr[None, :, 0], pts[:, None, 1] - tr[None, :, 1]).min(axis=1)
            out[i] = 0.5 * np.sum(d > 0.5)
        return out

    def no_way(self, pose, info, left_max, right_max):
        """No feasible heading: back up along the driven ground, else wait (people move) / abort."""
        now = time.time()
        # 1st: forget stale obstacles right around the rover (the camera sees only ahead; cells
        # behind it may be left from carrying it) and look again; then back up / wait
        if now < self.clear_wait_until or self.request_clear('no free direction'):
            self.mode = 'WAIT'
            info['why'] = 'clearing old obstacles around the rover, looking again'
            return (0.0, 0.0), info
        if self.start_backup(pose, 'no free direction'):
            cmd = self.backup_step(pose)
            if cmd is not None:
                info['why'] = 'no free direction: backing up'
                return cmd, info
        if self.t_blocked is None:
            self.t_blocked = now
        if now - self.t_blocked > self.P['blocked_timeout']:
            self.set_outcome('aborted: blocked')
        self.mode = 'WAIT'
        info['why'] = 'blocked: waiting'
        return (0.0, 0.0), info

    def on_link(self, msg):
        self.link_seen = True
        ok = msg.data.startswith(('wifi:', 'bt:', '/dev/', 'dry-run', 'sim')) or ':' in msg.data and 'disconnected' not in msg.data
        if ok and self.link_ok_since is None:
            self.link_ok_since = time.time()
        elif not ok:
            self.link_ok_since = None

    def request_clear(self, reason, every=8.0):
        """Ask local_map to forget static obstacles around the rover (at most every `every` s)."""
        now = time.time()
        if now - self.t_clear < every or not self.clear_cli.service_is_ready():
            return False
        self.t_clear, self.clear_wait_until = now, now + 0.8
        self.clear_cli.call_async(Trigger.Request())
        self.n_recoveries += 1
        self.get_logger().info(f'clearing obstacles around the rover ({reason})')
        return True

    def start_backup(self, pose, reason):
        """Start backing up if the rear corridor is known free (driven / seen ground)."""
        bx, by, th = self.arc(0.0, self.P['backup_distance'] + 0.1, direction=-1.0)
        s = self.free_along(bx, by, th, pose, direction=-1.0)
        if s < 0.15:
            return False
        if self.backups_without_progress >= self.P['max_backups_without_progress']:
            self.set_outcome('aborted: backup limit without goal progress')
            return False
        self.backups_without_progress += 1
        self.backup_deadline = time.time() + min(8.0, s / max(self.P['v_reverse'], 0.01) + 2.0)
        self.mode = 'BACKUP'
        self.backup_from = (pose[0], pose[1], min(self.P['backup_distance'], s))
        self.tabu_h, self.tabu_until = pose[2], time.time() + 15.0   # the heading that got stuck
        self.heading_abs = None                                       # no pull back to it
        self.backup_reason = reason
        self.n_recoveries += 1
        self.spin_target = None
        self.get_logger().info(f'backing up {self.backup_from[2]:.2f} m ({reason})')
        return True

    def backup_step(self, pose):
        if self.backup_from is None:
            return None
        if time.time() >= self.backup_deadline:
            # 2026-12-09: end the back-up and decide again (it used to abort the whole goal - one
            # slow reverse on stone, or the governor holding it, ended navigation with "recovery
            # failed"). The goal is still bounded by max_backups_without_progress / progress_timeout.
            self.backup_from = None
            self.get_logger().warn('back-up did not finish in time: deciding again')
            return None
        x0, y0, dist = self.backup_from
        if math.hypot(pose[0] - x0, pose[1] - y0) >= dist - 0.03:
            self.backup_from = None
            return None
        bx, by, th = self.arc(0.0, 0.3, direction=-1.0)
        if self.free_along(bx, by, th, pose, direction=-1.0) < 0.1:
            self.backup_from = None
            return None
        return (-self.P['v_reverse'], 0.0)

    # ------------------------------------------------------------------ visualisation
    def publish_candidates(self, info):
        """/navigator/candidates (JSON, for run_recorder / render_run) and
        /navigator/candidates_markers (RViz): every heading the direction selection scored this
        cycle (free corridor length, feasible, score), the arcs it tried, and what it chose."""
        if self.last_carrot is None or self.grid is None:
            return
        pose, carrot, goal_xy = self.last_carrot
        d = {'t': round(time.time(), 3), 'frame': self.grid[3], 'mode': self.mode, 'why': info.get('why'),
             'pose': [round(pose[0], 3), round(pose[1], 3), round(pose[2], 4)],
             'carrot': [round(carrot[0], 2), round(carrot[1], 2)], 'goal': [round(goal_xy[0], 2), round(goal_xy[1], 2)],
             'v': info.get('v'), 'w': info.get('w'), 'h': info.get('h'), 'src': self.turn_src,
             'padding': info.get('padding', 'on')}
        c = self.cand
        if c is not None:
            d['step'] = round(float(self.headings[1] - self.headings[0]), 4)
            d['h0'] = round(float(self.headings[0]), 4)
            d['f'] = [round(float(x), 2) for x in c['f']]
            d['score'] = [round(float(x), 2) for x in c['score']]
            d['feas'] = ''.join('1' if x else '0' for x in c['feas'])
        if self.arcs_eval:
            d['arcs'] = [[round(k, 3), round(s, 2), round(v, 2)] for k, s, v in self.arcs_eval]
        if self.chosen_arc is not None:
            k, s, v, src = self.chosen_arc
            d['arc'] = [round(k, 3), round(s, 2), round(v, 2), src]
        self.pub_cand.publish(String(data=json.dumps(d, separators=(',', ':'))))
        if self.pub_cand_mk.get_subscription_count() == 0:
            return
        ma = MarkerArray()
        stamp = self.get_clock().now().to_msg()
        cw, sw = math.cos(pose[2]), math.sin(pose[2])

        def mk(ns, mid, typ, rgba, width):
            m = Marker()
            m.header.frame_id, m.header.stamp = self.grid[3], stamp
            m.ns, m.id, m.type, m.action = ns, mid, typ, Marker.ADD
            m.pose.orientation.w = 1.0
            m.scale.x = width
            m.color = ColorRGBA(r=rgba[0], g=rgba[1], b=rgba[2], a=rgba[3])
            m.lifetime.nanosec = 500_000_000
            return m
        if c is not None:
            ok = mk('headings_ok', 0, Marker.LINE_LIST, (0.2, 0.8, 1.0, 0.7), 0.015)
            bad = mk('headings_blocked', 1, Marker.LINE_LIST, (1.0, 0.25, 0.2, 0.5), 0.01)
            for h, f, fe in zip(self.headings, c['f'], c['feas']):
                a = pose[2] + float(h)
                L = max(0.15, min(float(f), self.P['scan_range']))
                (ok if fe else bad).points += [Point(x=pose[0], y=pose[1], z=0.05),
                                               Point(x=pose[0] + L * math.cos(a), y=pose[1] + L * math.sin(a), z=0.05)]
            ma.markers += [ok, bad]
        tried = mk('arcs_tried', 2, Marker.LINE_LIST, (0.9, 0.9, 0.9, 0.6), 0.012)
        for k, s, v in self.arcs_eval:
            bx, by, _ = self.arc(k, max(0.1, min(s, 2.5)))
            pts = [Point(x=pose[0] + cw * x - sw * y, y=pose[1] + sw * x + cw * y, z=0.06) for x, y in zip(bx, by)]
            for p0, p1 in zip(pts[:-1], pts[1:]):
                tried.points += [p0, p1]
        if tried.points:
            ma.markers.append(tried)
        if self.chosen_arc is not None:
            k, s, v, _ = self.chosen_arc
            best = mk('arc_chosen', 3, Marker.LINE_STRIP, (0.1, 1.0, 0.2, 1.0), 0.05)
            bx, by, _ = self.arc(k, max(0.1, min(s, 2.5)))
            best.points = [Point(x=pose[0] + cw * x - sw * y, y=pose[1] + sw * x + cw * y, z=0.08) for x, y in zip(bx, by)]
            ma.markers.append(best)
        self.pub_cand_mk.publish(ma)

    def publish_arrow(self, pose, h, f, carrot):
        ma = MarkerArray()
        m = Marker()
        m.header.frame_id = self.grid[3]
        m.header.stamp = self.get_clock().now().to_msg()
        m.ns, m.id, m.type, m.action = 'direction', 0, Marker.ARROW, Marker.ADD
        a = pose[2] + h
        L = max(0.4, min(f, 2.5))
        m.points = [Point(x=pose[0], y=pose[1], z=0.3),
                    Point(x=pose[0] + L * math.cos(a), y=pose[1] + L * math.sin(a), z=0.3)]
        m.scale.x, m.scale.y, m.scale.z = 0.08, 0.18, 0.2
        m.color = ColorRGBA(r=0.1, g=0.9, b=0.3, a=0.9)
        ma.markers.append(m)
        c = Marker()
        c.header = m.header
        c.ns, c.id, c.type, c.action = 'carrot', 1, Marker.SPHERE, Marker.ADD
        c.pose.position.x, c.pose.position.y, c.pose.position.z = float(carrot[0]), float(carrot[1]), 0.3
        c.pose.orientation.w = 1.0
        c.scale.x = c.scale.y = c.scale.z = 0.2
        c.color = ColorRGBA(r=1.0, g=0.6, b=0.0, a=0.9)
        ma.markers.append(c)
        self.pub_mk.publish(ma)
        # trail for the escape heuristic (every ~0.3 m)
        tr = getattr(self, 'trail', None)
        if tr is None:
            self.trail = tr = []
        if not tr or math.hypot(pose[0] - tr[-1][0], pose[1] - tr[-1][1]) > 0.3:
            tr.append((pose[0], pose[1]))
            del tr[:-200]


def main():
    rclpy.init()
    node = Navigator()
    ex = MultiThreadedExecutor(num_threads=4)
    ex.add_node(node)
    try:
        ex.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node.pub_cmd.publish(Twist())
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
