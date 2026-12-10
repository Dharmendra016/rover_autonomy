#!/usr/bin/env python3
"""
Free space the camera has actually SEEN, as a polygon ("fan") in base_footprint.

Adapted from vineyard_rover_algorithm (vy_geometry.free_space_fan). For every bearing bin
(1 deg): free from the first visible ground point out to as far as drivable ground is seen
continuously, cut just before the first obstacle in that bin. Outside the fan nothing is known
to be free - local_map_node keeps it UNKNOWN, and speed_governor never brakes into unknown.

Input: the clouds perception_node (real camera) or pvc_sim (simulation) already publish:
  /perception/ground     PointCloud2 base_footprint, drivable points
  /perception/obstacles  PointCloud2 base_footprint, obstacle points (incl. holes)
  /perception/dynamic    PointCloud2 base_footprint, discs around people/animals (optional)
Both are stamped with the camera capture time; the fan gets the ground cloud's stamp.

Output: /perception/freespace  PolygonStamped base_footprint

See-through (2026-12-09): in a bearing where the camera sees GROUND within `see_through` m of its
foot (normally 0.30-0.37 m: the bottom of the image), nothing taller than ~10-15 cm can stand
between the camera and that ground point - it would hide it. The fan then starts at the camera's
foot, so local_map_node clears remembered obstacle cells in the blind strip at the bumper. Before,
cells there (left by a person who walked away, or smeared by odometry in a spot turn) could
never be cleared: the rover reported "touching" and refused to move with nothing in front of it.
A real obstacle at the bumper hides the ground in its bearings, so those bearings are not cleared.
"""
import array

import numpy as np
import rclpy
from geometry_msgs.msg import Point32, PolygonStamped
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import PointCloud2
from tf2_ros import Buffer, TransformListener

QOS = QoSProfile(depth=2, reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST)


def cloud_xyz(msg):
    if msg.width * msg.height == 0:
        return np.zeros((0, 3), np.float32)
    raw = np.frombuffer(bytes(msg.data) if isinstance(msg.data, array.array) else msg.data,
                        np.uint8).reshape(-1, msg.point_step)
    return raw[:, :12].copy().view(np.float32).reshape(-1, 3)


def free_space_fan(P_drive, P_obs, cam_xy, hfov, max_range, bin_deg=1.0, blind=1.0,
                   gap_base=0.25, gap_per_m=0.06):
    """(bin edges, inner radius, outer radius) per bearing bin around the camera's ground point."""
    nb = int(np.ceil(np.degrees(hfov) / bin_deg))
    edges = np.linspace(-hfov / 2, hfov / 2, nb + 1)
    radii = np.zeros(nb, np.float32)
    inner = np.zeros(nb, np.float32)

    def polar(P):
        d = P[:, :2] - cam_xy
        return np.arctan2(d[:, 1], d[:, 0]), np.hypot(d[:, 0], d[:, 1])

    tb_d, rd = polar(P_drive) if len(P_drive) else (np.zeros(0), np.zeros(0))
    tb_o, ro = polar(P_obs) if len(P_obs) else (np.zeros(0), np.zeros(0))
    bd = np.digitize(tb_d, edges) - 1
    bo = np.digitize(tb_o, edges) - 1
    r_obs = np.full(nb, np.inf)
    if len(ro):
        ok = (bo >= 0) & (bo < nb)
        np.minimum.at(r_obs, bo[ok], ro[ok])
    ok = (bd >= 0) & (bd < nb)
    bd, rd = bd[ok], rd[ok]
    order = np.lexsort((rd, bd))                 # by bin, then range
    bd, rd = bd[order], rd[order]
    starts = np.searchsorted(bd, np.arange(nb + 1))
    for b in range(nb):
        r = rd[starts[b]:starts[b + 1]]
        r = r[r < r_obs[b]]                      # ground beyond an obstacle is not a free path
        if len(r) == 0 or r[0] > blind:
            continue
        gaps = np.diff(r) > (gap_base + gap_per_m * r[:-1])
        r_cont = r[np.argmax(gaps)] if gaps.any() else r[-1]
        radii[b] = max(0.0, min(r_cont, r_obs[b] - 0.10, max_range))
        inner[b] = min(r[0], radii[b])
    return edges, inner, radii


def fan_polygon(edges, inner, radii, cam_xy):
    """Ring-sector staircase: outer edge out, inner edge back. No interpolation across bins,
    so nothing behind an obstacle in one bin is claimed free by its neighbour."""
    cx, cy = cam_xy
    outer, inn = [], []
    for b in range(len(radii)):
        r0, r1 = (inner[b], radii[b]) if radii[b] > 0 else (0.0, 0.0)
        for th in (edges[b], edges[b + 1]):
            outer.append((cx + r1 * np.cos(th), cy + r1 * np.sin(th)))
            inn.append((cx + r0 * np.cos(th), cy + r0 * np.sin(th)))
    return outer + inn[::-1]


class FreeSpace(Node):
    def __init__(self):
        super().__init__('freespace')
        p = self.declare_parameter
        p('base_frame', 'base_footprint')
        p('camera_frame', 'camera_link')
        p('hfov', 1.75)          # rad, undistorted AMB82 image (~100 deg)
        p('max_range', 4.0)      # m, as far as perception trusts its depth
        p('blind', 1.2)          # m, first ground point must be this close to the camera's foot
        p('bin_deg', 1.0)
        p('see_through', 0.45)   # m from the camera foot; 0 = off (see above)
        p('max_obstacle_age', 0.3)   # s, obstacle cloud this much older than the ground cloud: ignored
        gp = lambda n: self.get_parameter(n).value  # noqa: E731
        self.base, self.cam_frame = gp('base_frame'), gp('camera_frame')
        self.hfov, self.max_range, self.blind, self.bin = gp('hfov'), gp('max_range'), gp('blind'), gp('bin_deg')
        self.max_age = gp('max_obstacle_age')
        self.see_through = gp('see_through')
        self.cam_xy = None
        self.obs, self.dyn = None, None          # (stamp_s, points)
        self.tf_buf = Buffer()
        self.tf_l = TransformListener(self.tf_buf, self)
        self.create_subscription(PointCloud2, '/perception/obstacles', lambda m: self.on_obs(m, 'obs'), QOS)
        self.create_subscription(PointCloud2, '/perception/dynamic', lambda m: self.on_obs(m, 'dyn'), QOS)
        self.create_subscription(PointCloud2, '/perception/ground', self.on_ground, QOS)
        self.pub = self.create_publisher(PolygonStamped, '/perception/freespace', 5)
        self.get_logger().info(f'free-space fan: hfov {self.hfov:.2f} rad, range {self.max_range} m')

    @staticmethod
    def t(stamp):
        return stamp.sec + 1e-9 * stamp.nanosec

    def on_obs(self, msg, kind):
        val = (self.t(msg.header.stamp), cloud_xyz(msg))
        if kind == 'obs':
            self.obs = val
        else:
            self.dyn = val

    def camera_xy(self):
        if self.cam_xy is None:
            try:
                tr = self.tf_buf.lookup_transform(self.base, self.cam_frame, rclpy.time.Time()).transform.translation
                self.cam_xy = np.array([tr.x, tr.y])
                self.get_logger().info(f'camera at x={tr.x:.2f} y={tr.y:.2f} m in {self.base}')
            except Exception:  # noqa: BLE001
                return np.zeros(2)            # until TF is there: assume the base centre
        return self.cam_xy

    def on_ground(self, msg):
        ts = self.t(msg.header.stamp)
        Pg = cloud_xyz(msg)
        obs = [o[1] for o in (self.obs, self.dyn) if o is not None and abs(ts - o[0]) < self.max_age]
        Po = np.concatenate(obs) if obs else np.zeros((0, 3), np.float32)
        cam = self.camera_xy()
        edges, inner, radii = free_space_fan(Pg, Po, cam, self.hfov, self.max_range, self.bin, self.blind)
        if self.see_through > 0:
            inner = np.where((radii > 0) & (inner <= self.see_through), 0.0, inner)
        poly = PolygonStamped()
        poly.header = msg.header
        poly.header.frame_id = self.base
        if radii.max() > 0:
            for x, y in fan_polygon(edges, inner, radii, cam):
                poly.polygon.points.append(Point32(x=float(x), y=float(y), z=0.0))
        self.pub.publish(poly)


def main():
    rclpy.init()
    node = FreeSpace()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
