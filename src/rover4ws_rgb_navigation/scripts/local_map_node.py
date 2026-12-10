#!/usr/bin/env python3
"""
Decaying local obstacle map for Nav2 (RGB-only stack, planner:=mppi).

Nav2's ObstacleLayer never forgets: a cell is only cleared when a camera ray passes through
it again. With a forward-only camera, everything a moving person leaves beside or behind the
robot stays marked forever - a ghost wall that froze the robot in the walker's lane.

This node keeps two evidence grids (odom frame, 10 x 10 m, 5 cm, rolling):
  static   /rgb/obstacles (+) and /rgb/freespace (-), occupied after >= 2 frames of evidence,
           decay tau = 20 s (remembers rocks beside the robot, forgets single-frame errors)
  dynamic  /rgb/dynamic (people / vehicles incl. predicted positions), decay tau = 1 s
and publishes their union as /rgb_nav/local_map (nav_msgs/OccupancyGrid: 100 occupied,
0 free, -1 unknown) at 10 Hz. The Nav2 local costmap reads it with a StaticLayer and inflates it.
"""
import array
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))

import numpy as np  # noqa: E402
import rclpy  # noqa: E402
from nav_msgs.msg import OccupancyGrid  # noqa: E402
from rclpy.node import Node  # noqa: E402
from rclpy.qos import QoSProfile, ReliabilityPolicy  # noqa: E402
from sensor_msgs.msg import PointCloud2  # noqa: E402
from tf2_ros import Buffer, TransformListener  # noqa: E402

from local_map import LocalMap  # noqa: E402


def yaw_of(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


class LocalMapNode(Node):

    def __init__(self):
        super().__init__('local_map')
        self.declare_parameter('static_tau', 20.0)
        self.declare_parameter('dynamic_tau', 1.0)
        self.static = LocalMap(tau=self.get_parameter('static_tau').value)
        # dynamic: one hit is enough (people are confirmed by YOLO), fades fast
        self.dynamic = LocalMap(tau=self.get_parameter('dynamic_tau').value, hit=1.0, miss=0.0,
                                occ_thresh=0.3)
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        qos = QoSProfile(depth=5, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.pending = {'obs': [], 'free': [], 'dyn': []}
        for topic, key in (('/rgb/obstacles', 'obs'), ('/rgb/freespace', 'free'), ('/rgb/dynamic', 'dyn')):
            self.create_subscription(PointCloud2, topic, lambda m, k=key: self.on_cloud(m, k), qos)
        self.pub = self.create_publisher(OccupancyGrid, '/rgb_nav/local_map', 2)
        self.create_timer(0.1, self.update)

    def pose(self, stamp=None):
        for t in ((stamp,) if stamp is not None else ()) + (rclpy.time.Time(),):
            try:
                tf = self.tf_buffer.lookup_transform('odom', 'base_footprint', t)
                return tf.transform.translation.x, tf.transform.translation.y, yaw_of(tf.transform.rotation)
            except Exception:  # noqa: BLE001
                continue
        return None

    def on_cloud(self, msg, key):
        pts = np.frombuffer(msg.data, np.float32).reshape(-1, 3)
        p = self.pose(msg.header.stamp)
        if p is None:
            return
        c, s = math.cos(p[2]), math.sin(p[2])
        xy = np.stack([p[0] + c * pts[:, 0] - s * pts[:, 1], p[1] + s * pts[:, 0] + c * pts[:, 1]], 1) \
            if len(pts) else np.zeros((0, 2))
        self.pending[key].append(xy)

    def clear_footprint(self, p, half_x=0.43, half_y=0.34):
        """
        The robot occupies its own footprint, so nothing can be there. Stale marks under the
        robot (a fading person, a one-frame mis-detection the forward camera cannot re-check)
        otherwise make every MPPI trajectory 'collide' and the robot freezes. Nav2's
        ObstacleLayer does this too (footprint_clearing); a StaticLayer does not.
        """
        m = self.static
        res = m.res
        r = int(math.ceil(math.hypot(half_x, half_y) / res))
        cx, cy = int((p[0] - m.ox) / res), int((p[1] - m.oy) / res)
        x0, x1 = max(cx - r, 0), min(cx + r + 1, m.n)
        y0, y1 = max(cy - r, 0), min(cy + r + 1, m.n)
        if x0 >= x1 or y0 >= y1:
            return
        yy, xx = np.mgrid[y0:y1, x0:x1]
        dx = m.ox + (xx + 0.5) * res - p[0]
        dy = m.oy + (yy + 0.5) * res - p[1]
        c, s = math.cos(p[2]), math.sin(p[2])
        inside = (np.abs(c * dx + s * dy) <= half_x) & (np.abs(-s * dx + c * dy) <= half_y)
        for g in (self.static.e, self.dynamic.e):
            sub = g[y0:y1, x0:x1]
            sub[inside] = np.minimum(sub[inside], -0.2)

    def update(self):
        p = self.pose()
        if p is None:
            return
        now = self.get_clock().now().nanoseconds * 1e-9
        for m in (self.static, self.dynamic):
            m.recenter(p[0], p[1])
            m.decay(now)
        # keep both grids aligned (dynamic follows static's origin)
        self.dynamic.ox, self.dynamic.oy = self.static.ox, self.static.oy
        empty = np.zeros((0, 2))
        for f in self.pending['free']:
            self.static.insert(empty, f)
        for o in self.pending['obs']:
            self.static.insert(o, empty)
        for d in self.pending['dyn']:
            self.dynamic.insert(d, empty)
        self.pending = {'obs': [], 'free': [], 'dyn': []}
        self.clear_footprint(p)

        data = np.full(self.static.e.shape, -1, np.int8)
        data[self.static.e < -0.05] = 0
        data[(self.static.e > self.static.occ) | (self.dynamic.e > self.dynamic.occ)] = 100
        g = OccupancyGrid()
        g.header.frame_id = 'odom'
        g.header.stamp = self.get_clock().now().to_msg()
        g.info.resolution = self.static.res
        g.info.width = g.info.height = self.static.n
        g.info.origin.position.x, g.info.origin.position.y = self.static.ox, self.static.oy
        g.info.origin.orientation.w = 1.0
        g.data = array.array('b', data.tobytes())   # list() would cost rclpy ~10 ms per check
        self.pub.publish(g)


def main():
    rclpy.init()
    node = LocalMapNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
