#!/usr/bin/env python3
"""
Ground-plane visual odometry for a camera at a known height (no depth network, no SLAM).

Per frame:
  1. Corners on the ground in front of the rover (lower part of the image, rays that hit the
     floor 0.5-3.0 m ahead), tracked from the previous frame with pyramidal Lucas-Kanade
     (+ forward-backward check).
  2. Both ends of every track are projected onto the ground plane through the camera pose
     (height measured, tilt from perception's auto-tilt on /perception/scale_fit).
  3. Ground points are fixed in the world, so their apparent 2D motion is the rover's motion:
     2-point RANSAC + least squares (Kabsch) -> dx, dy, dyaw. Walls, people and anything that
     moves on its own are outliers.
  4. Health gate: too few inliers / implausible speed -> nothing is published for that frame
     (the EKF then coasts on the motor commands).

Publishes /vo/odom (nav_msgs/Odometry, twist in base_footprint, stamped at image capture) and
/vo/status [tracked, inliers, healthy].
"""
import math

import cv2
import numpy as np
import rclpy
from nav_msgs.msg import Odometry
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import Float32MultiArray
from tf2_ros import Buffer, TransformListener


def quat_to_rot(q):
    x, y, z, w = q.x, q.y, q.z, q.w
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def rot_x(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def rot_z(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def rigid_2d(a, b):
    """Least-squares R, t with b ~ R a + t (2D)."""
    ca, cb = a.mean(0), b.mean(0)
    H = (a - ca).T @ (b - cb)
    th = math.atan2(H[0, 1] - H[1, 0], H[0, 0] + H[1, 1])
    R = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
    return R, cb - R @ ca, th


class GroundVO(Node):

    def __init__(self):
        super().__init__('ground_vo')
        p = self.declare_parameter
        p('base_frame', 'base_footprint')
        p('min_range', 0.5)
        p('max_range', 3.0)
        p('max_features', 400)
        p('ransac_tol', 0.04)          # m
        p('min_inliers', 20)
        p('min_inlier_ratio', 0.35)
        p('max_speed', 0.8)            # m/s
        p('max_yaw_rate', 1.5)         # rad/s
        gp = lambda n: self.get_parameter(n).value  # noqa: E731
        self.base = gp('base_frame')
        self.rmin, self.rmax = gp('min_range'), gp('max_range')
        self.nfeat, self.tol = gp('max_features'), gp('ransac_tol')
        self.min_in, self.min_ratio = gp('min_inliers'), gp('min_inlier_ratio')
        self.vmax, self.wmax = gp('max_speed'), gp('max_yaw_rate')

        self.K = None
        self.R0 = self.t = None
        self.dpitch = self.droll = 0.0
        self.prev = None                     # (gray, stamp)
        self.mask = None
        self.lost = 0
        self.tfb = Buffer()
        TransformListener(self.tfb, self)
        qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST)
        self.create_subscription(CameraInfo, '/camera/camera_info', self.on_info, qos)
        self.create_subscription(Image, '/camera/image_raw', self.on_image, qos)
        self.create_subscription(Float32MultiArray, '/perception/scale_fit', self.on_fit, 5)
        self.pub = self.create_publisher(Odometry, '/vo/odom', 10)
        self.pub_status = self.create_publisher(Float32MultiArray, '/vo/status', 10)
        self.stats = []

    def on_info(self, msg):
        if self.K is None:
            self.K = np.array(msg.k).reshape(3, 3)

    def on_fit(self, msg):
        if len(msg.data) >= 6 and msg.data[3] > 0.5:
            self.dpitch, self.droll = float(msg.data[4]), float(msg.data[5])

    def geometry(self, frame):
        if self.R0 is not None:
            return True
        if self.K is None:
            return False
        try:
            tf = self.tfb.lookup_transform(self.base, frame, rclpy.time.Time(), timeout=Duration(seconds=0.1))
        except Exception:  # noqa: BLE001
            return False
        self.R0 = quat_to_rot(tf.transform.rotation)
        tr = tf.transform.translation
        self.t = np.array([tr.x, tr.y, tr.z])
        return True

    def to_ground(self, px):
        """pixels (N,2) -> ground points (N,2) in base frame, plus validity."""
        R = self.R0 @ rot_x(-self.dpitch) @ rot_z(self.droll)
        K = self.K
        rays = np.stack([(px[:, 0] - K[0, 2]) / K[0, 0], (px[:, 1] - K[1, 2]) / K[1, 1],
                         np.ones(len(px))], 1) @ R.T
        with np.errstate(divide='ignore', invalid='ignore'):
            s = -self.t[2] / rays[:, 2]
        P = self.t[None, :2] + s[:, None] * rays[:, :2]
        r = np.hypot(P[:, 0], P[:, 1])
        ok = (rays[:, 2] < -1e-3) & (r > self.rmin) & (r < self.rmax)
        return P, ok

    def ground_mask(self, h, w):
        vv, uu = np.mgrid[0:h, 0:w]
        _, ok = self.to_ground(np.stack([uu.ravel(), vv.ravel()], 1).astype(float))
        m = ok.reshape(h, w).astype(np.uint8) * 255
        m[:12] = 0
        m[-12:] = 0
        m[:, :12] = 0
        m[:, -12:] = 0
        return m

    def on_image(self, msg):
        if not self.geometry(msg.header.frame_id or 'camera_optical_frame'):
            return
        img = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.width, 3)
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY if msg.encoding == 'rgb8' else cv2.COLOR_BGR2GRAY)
        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        if self.mask is None or self.mask.shape != gray.shape:
            self.mask = self.ground_mask(*gray.shape)
        prev, self.prev = self.prev, (gray, stamp)
        if prev is None:
            return
        g0, t0 = prev
        dt = stamp - t0
        if dt <= 0.0 or dt > 0.6:
            return                                      # gap (camera freeze): don't integrate across it
        p0 = cv2.goodFeaturesToTrack(g0, self.nfeat, 0.01, 7, mask=self.mask, blockSize=7)
        tracked = inl_n = 0
        healthy = False
        if p0 is not None and len(p0) >= self.min_in:
            lk = dict(winSize=(21, 21), maxLevel=3, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
            p1, st, _ = cv2.calcOpticalFlowPyrLK(g0, gray, p0, None, **lk)
            q0, st2, _ = cv2.calcOpticalFlowPyrLK(gray, g0, p1, None, **lk)
            good = (st.ravel() == 1) & (st2.ravel() == 1) & (np.linalg.norm((p0 - q0).reshape(-1, 2), axis=1) < 0.8)
            a_px, b_px = p0.reshape(-1, 2)[good], p1.reshape(-1, 2)[good]
            A, okA = self.to_ground(a_px)
            B, okB = self.to_ground(b_px)
            ok = okA & okB
            A, B = A[ok], B[ok]
            tracked = len(A)
            if tracked >= self.min_in:
                # ground point seen at A (prev base frame) is at B now: A = R_m B + t_m (= rover motion)
                rng = np.random.default_rng()
                best = None
                for _ in range(80):
                    i, j = rng.choice(tracked, 2, replace=False)
                    if np.linalg.norm(B[i] - B[j]) < 0.15:
                        continue
                    R, t, _ = rigid_2d(B[[i, j]], A[[i, j]])
                    inl = np.linalg.norm(B @ R.T + t - A, axis=1) < self.tol
                    if best is None or inl.sum() > best.sum():
                        best = inl
                if best is not None and best.sum() >= self.min_in:
                    R, t, th = rigid_2d(B[best], A[best])
                    inl_n = int(best.sum())
                    vx, vy, wz = t[0] / dt, t[1] / dt, th / dt
                    if inl_n / tracked >= self.min_ratio and math.hypot(vx, vy) < self.vmax and abs(wz) < self.wmax:
                        healthy = True
                        self.publish(msg.header.stamp, vx, vy, wz, inl_n)
        self.pub_status.publish(Float32MultiArray(data=[float(tracked), float(inl_n), 1.0 if healthy else 0.0]))
        self.stats.append(healthy)
        if len(self.stats) >= 150:
            self.get_logger().info(f'ground VO healthy on {100 * np.mean(self.stats):.0f} % of frames '
                                   f'(last: {tracked} tracked, {inl_n} inliers)')
            self.stats = []

    def publish(self, stamp, vx, vy, wz, inliers):
        o = Odometry()
        o.header.stamp, o.header.frame_id, o.child_frame_id = stamp, 'odom', self.base
        o.twist.twist.linear.x, o.twist.twist.linear.y, o.twist.twist.angular.z = vx, vy, wz
        var = 0.0009 * max(1.0, 60.0 / inliers)          # (3 cm/s)^2 at 60 inliers
        c = [0.0] * 36
        c[0], c[7], c[35] = var, var, var * 4
        c[14] = c[21] = c[28] = 1e6
        o.twist.covariance = c
        o.pose.covariance = [1e6 if i % 7 == 0 else 0.0 for i in range(36)]
        self.pub.publish(o)


def main():
    rclpy.init()
    node = GroundVO()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
