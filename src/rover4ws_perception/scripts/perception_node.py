#!/usr/bin/env python3
"""
One-camera perception for the PVC rover: metric depth + obstacles + labelled objects, one GPU process.

Per camera frame (undistorted pinhole image from camera_node):
  1. Depth Anything V2 (relative inverse depth q, affine-invariant: 1/Z = a*q + b).
  2. Metric scale from the ground: the lens height is known (measured), so every pixel whose ray
     hits the floor has a known floor depth Zg. Floor pixels satisfy 1/Zg = a*q + b; obstacles are
     outliers. RANSAC + least squares -> (a, b). Works on any roughly flat ground (tiles, road,
     paving) - no targets, no surface-specific calibration.
  3. Automatic camera tilt: the mount's pitch/roll are not trusted. Every `tilt_every` frames the
     fit is repeated for small pitch/roll offsets; the offset where the most pixels agree with a
     flat floor wins and is low-pass filtered. A wrong pitch bends the floor in depth, so it is
     identifiable; the height is not (it trades off against scale), so it stays the measured value.
  4. 3D points in base_footprint, classified by height: obstacle (min..max height, or a hole
     deeper than negative_obstacle_depth) / ground. Only up to max_range (monocular depth gets
     unreliable far away).
  5. YOLO11n (same CUDA context): each box gets a class, a distance (median metric depth of the
     box centre region) and a 3D position. People, animals and vehicles are also published as
     "dynamic" obstacle discs with a larger radius, so the planner keeps clear of them.

Publishes
  /perception/depth          Image 32FC1 metres, same header as the RGB frame (RTAB-Map input)
  /perception/obstacles      PointCloud2 base_footprint (costmaps, safety gate)
  /perception/ground         PointCloud2 base_footprint (costmap clearing)
  /perception/points         PointCloud2 base_footprint, obstacles + ground (RTAB-Map grid)
  /perception/dynamic        PointCloud2 base_footprint, discs around people/animals/vehicles
  /perception/movers         PointCloud2 base_footprint, the same discs for people/animals only
  /perception/objects        vision_msgs/Detection3DArray (class, score, position, size)
  /perception/object_markers visualization_msgs/MarkerArray (RViz labels "person 2.4 m")
  /perception/labels         Image mono8 on the stride grid: 0 unknown, 1 ground, 2 obstacle (when subscribed)
  /perception/annotated      Image bgr8: camera + boxes + distances + depth inset (debug, when subscribed)
  /perception/scale_fit      Float32MultiArray [a, b, inlier_frac, valid, pitch_offset, roll_offset]

Speed (2026-12-04): Depth Anything runs as a TensorRT fp16 engine when `depth_engine` exists
(11 ms instead of 71 ms in PyTorch on the Orin; build it with tools/build_depth_engine.sh), YOLO
runs on every `detect_every`-th frame.
Camera tilt per frame (2026-12-04): the body rocks ~1 deg (p95 1.5 deg) on paving while driving,
which puts floor 2 m ahead 5 cm "high" - close to the 7 cm obstacle threshold. The fast part of
the IMU roll/pitch (high-pass, `imu_tilt_tau`) is added to the slow auto-tilt every frame.

If the floor fit fails (no floor visible, e.g. right in front of a wall) the last good fit is held
for `fit_hold_time`; after that nothing is published and the safety gate stops the rover.
"""
import array
import bisect
import math
import os
import time
from collections import deque

import cv2
import numpy as np
import rclpy
from geometry_msgs.msg import Pose
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CameraInfo, Image, Imu, PointCloud2, PointField
from std_msgs.msg import Float32MultiArray
from tf2_ros import Buffer, TransformListener
from vision_msgs.msg import Detection3D, Detection3DArray, ObjectHypothesisWithPose
from visualization_msgs.msg import Marker, MarkerArray

# keep-clear disc radius (m) around detected people/animals/vehicles (or half the box width if
# larger). 2026-12-04: vehicles were 0.8-2.0 m, so a PARKED scooter 1.1 m away blocked the rover
# itself; depth already marks the vehicle body, the disc is only a margin.
DYNAMIC = {'person': 0.45, 'bicycle': 0.35, 'motorcycle': 0.45, 'car': 0.6, 'bus': 1.0, 'truck': 1.0,
           'dog': 0.4, 'cat': 0.3, 'horse': 0.8, 'cow': 0.9, 'sheep': 0.6, 'bird': 0.2}
# things that walk away: their depth points must not become long-lived STATIC obstacles in the map
# (2026-12-09: a person standing 10 s in front of the rover left 'occupied' cells for up to 150 s,
# in the blind strip at the bumper -> "touching" / "blocked: waiting" long after they had left).
# Published on /perception/movers; local_map_node does not count static evidence inside them.
# Vehicles are NOT movers: a parked scooter must stay remembered when it leaves the camera view.
MOVERS = {'person', 'dog', 'cat', 'horse', 'cow', 'sheep', 'bird'}
# 2026-12-09: a helmet on the ground was 'person' 0.44-0.46 (and 'boat', 'train', 'motorcycle 0.65 m' at
# 0.35-0.44). A person disc made the rover wait for it to walk away, and the movers mask then DELETED
# the helmet's real depth evidence from the map -> it could drive into it. Discs now need a confident
# detection whose real height (box height x depth / focal length) fits the class. A box cut off by
# the image edge can only be checked against what is visible, so it passes the height test.
DISC_CONF = 0.5
# Thresholds keep ~95 % of the confident (>= 0.6) detections in all recorded runs (5th percentile:
# person 0.41 m, motorcycle 0.31 m - people are often partly hidden) and reject the 0.24 m helmet.
MIN_HEIGHT = {'person': 0.38, 'bicycle': 0.3, 'motorcycle': 0.28, 'car': 0.25, 'bus': 0.8, 'truck': 0.8,
              'dog': 0.15, 'cat': 0.1, 'horse': 0.5, 'cow': 0.5, 'sheep': 0.3, 'bird': 0.04}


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


def make_cloud(points, frame, stamp):
    msg = PointCloud2()
    msg.header.frame_id, msg.header.stamp = frame, stamp
    msg.height, msg.width = 1, len(points)
    msg.fields = [PointField(name=n, offset=4 * i, datatype=PointField.FLOAT32, count=1)
                  for i, n in enumerate('xyz')]
    msg.is_bigendian, msg.point_step, msg.row_step, msg.is_dense = False, 12, 12 * len(points), True
    msg.data = array.array('B', np.asarray(points, np.float32).tobytes())  # skips rclpy byte checks
    return msg


class DepthAnythingV2:
    def __init__(self, model_name, input_w, input_h, cache_dir, offline, logger):
        import torch
        from transformers import AutoModelForDepthEstimation
        self.torch = torch
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.dtype = torch.float16 if self.device == 'cuda' else torch.float32
        logger.info(f'loading {model_name} on {self.device}')
        self.model = AutoModelForDepthEstimation.from_pretrained(
            model_name, cache_dir=cache_dir, local_files_only=offline).to(self.device, self.dtype).eval()
        self.size = (input_h, input_w)
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(1, 3, 1, 1)

    def __call__(self, rgb):
        torch = self.torch
        h, w = rgb.shape[:2]
        with torch.inference_mode():
            x = torch.from_numpy(rgb).to(self.device).permute(2, 0, 1)[None].float() / 255.0
            x = torch.nn.functional.interpolate(x, size=self.size, mode='bilinear', align_corners=False)
            x = ((x - self.mean) / self.std).to(self.dtype)
            q = self.model(pixel_values=x).predicted_depth[:, None].float()
            q = torch.nn.functional.interpolate(q, size=(h, w), mode='bilinear', align_corners=False)
        return q[0, 0].cpu().numpy()


class DepthAnythingTRT:
    """The same model as a TensorRT engine (ONNX export at the node's input size, fp16)."""

    def __init__(self, engine_path, input_w, input_h, logger):
        import tensorrt as trt
        import torch
        self.torch = torch
        self.trt_logger = trt.Logger(trt.Logger.WARNING)
        with open(engine_path, 'rb') as f:
            self.engine = trt.Runtime(self.trt_logger).deserialize_cuda_engine(f.read())
        if self.engine is None:
            raise RuntimeError(f'cannot load {engine_path}')
        self.ctx = self.engine.create_execution_context()
        names = [self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)]
        inp = [n for n in names if self.engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT][0]
        out = [n for n in names if self.engine.get_tensor_mode(n) == trt.TensorIOMode.OUTPUT][0]
        ishape, oshape = tuple(self.engine.get_tensor_shape(inp)), tuple(self.engine.get_tensor_shape(out))
        if ishape[2:] != (input_h, input_w):
            raise RuntimeError(f'engine input {ishape} != {input_h}x{input_w}')
        tdt = {trt.DataType.FLOAT: torch.float32, trt.DataType.HALF: torch.float16}
        self.x = torch.empty(ishape, dtype=tdt[self.engine.get_tensor_dtype(inp)], device='cuda')
        self.y = torch.empty(oshape, dtype=tdt[self.engine.get_tensor_dtype(out)], device='cuda')
        self.ctx.set_tensor_address(inp, self.x.data_ptr())
        self.ctx.set_tensor_address(out, self.y.data_ptr())
        self.stream = torch.cuda.Stream()
        self.size = (input_h, input_w)
        self.mean = torch.tensor([0.485, 0.456, 0.406], device='cuda').view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device='cuda').view(1, 3, 1, 1)
        logger.info(f'Depth Anything: TensorRT engine {engine_path}')

    def __call__(self, rgb):
        torch = self.torch
        h, w = rgb.shape[:2]
        with torch.inference_mode(), torch.cuda.stream(self.stream):
            x = torch.from_numpy(rgb).to('cuda', non_blocking=True).permute(2, 0, 1)[None].float() / 255.0
            x = torch.nn.functional.interpolate(x, size=self.size, mode='bilinear', align_corners=False)
            self.x.copy_((x - self.mean) / self.std)
            self.ctx.execute_async_v3(self.stream.cuda_stream)
            q = self.y.float().reshape(1, 1, *self.y.shape[-2:])
            q = torch.nn.functional.interpolate(q, size=(h, w), mode='bilinear', align_corners=False)
            out = q[0, 0].cpu()
        self.stream.synchronize()
        return out.numpy()


class PerceptionNode(Node):

    def __init__(self):
        super().__init__('perception')
        p = self.declare_parameter
        p('model_name', 'depth-anything/Depth-Anything-V2-Small-hf')
        p('model_cache_dir', '~/aisense/rover/depth_models')
        p('model_offline', True)
        # TensorRT engine of the same model (fp16); PyTorch is used if it is missing or fails
        p('depth_engine', '~/aisense/rover/depth_models/trt/da2_small_294x518_fp16.engine')
        p('input_width', 518)
        p('input_height', 294)
        p('base_frame', 'base_footprint')
        p('max_range', 4.0)
        p('min_obstacle_height', 0.07)
        p('max_obstacle_height', 1.0)
        p('negative_obstacle_depth', 0.12)
        p('ground_band', 0.05)
        p('cloud_stride', 4)
        p('fit_min_range', 0.4)
        p('fit_max_range', 2.2)          # near floor only: a sloped lane further on must not bias the fit
        p('fit_inlier_tol', 0.10)
        p('fit_min_inlier_fraction', 0.20)
        p('fit_hold_time', 0.6)
        p('auto_tilt', True)
        p('tilt_every', 10)
        p('tilt_limit', 0.14)          # rad (8 deg) max correction of the mount pitch/roll
        p('tilt_alpha', 0.2)
        # off: on 300 recorded real frames (2026-12-03) it did not raise the floor-fit inliers
        # (0.825 vs 0.828; the wrong sign gave 0.819) - the auto-tilt already absorbs most of it
        p('imu_tilt', False)          # add the fast part of the IMU roll/pitch every frame
        p('imu_tilt_tau', 1.0)        # s, high-pass time constant (slower = slope: left to the floor fit)
        p('imu_tilt_limit', 0.07)     # rad (4 deg) clamp of the per-frame correction
        p('detect', True)
        p('detect_every', 2)          # YOLO on every n-th frame (people discs persist 1.5 s in the map)
        p('yolo_weights', '~/aisense/rover/pi3/yolo11n.pt')
        p('yolo_conf', 0.35)
        p('yolo_imgsz', 640)
        gp = lambda n: self.get_parameter(n).value  # noqa: E731
        self.base_frame = gp('base_frame')
        self.max_range = gp('max_range')
        self.h_min, self.h_max = gp('min_obstacle_height'), gp('max_obstacle_height')
        self.neg, self.band, self.stride = gp('negative_obstacle_depth'), gp('ground_band'), gp('cloud_stride')
        self.fit_rng = (gp('fit_min_range'), gp('fit_max_range'))
        self.fit_tol, self.fit_min_frac, self.fit_hold = gp('fit_inlier_tol'), gp('fit_min_inlier_fraction'), gp('fit_hold_time')
        self.auto_tilt, self.tilt_every = gp('auto_tilt'), gp('tilt_every')
        self.tilt_limit, self.tilt_alpha = gp('tilt_limit'), gp('tilt_alpha')
        self.yolo_conf, self.yolo_imgsz = gp('yolo_conf'), gp('yolo_imgsz')

        os.environ.setdefault('HF_HUB_OFFLINE', '1')
        os.environ.setdefault('YOLO_OFFLINE', '1')
        self.depth = None
        eng = os.path.expanduser(gp('depth_engine'))
        if eng and os.path.exists(eng):
            try:
                self.depth = DepthAnythingTRT(eng, gp('input_width'), gp('input_height'), self.get_logger())
            except Exception as e:  # noqa: BLE001
                self.get_logger().warn(f'TensorRT engine not usable ({e}) - PyTorch instead')
        if self.depth is None:
            self.depth = DepthAnythingV2(gp('model_name'), gp('input_width'), gp('input_height'),
                                         os.path.expanduser(gp('model_cache_dir')), gp('model_offline'),
                                         self.get_logger())
        self.detect_every = max(1, int(gp('detect_every')))
        self.imu_tilt, self.imu_tau, self.imu_lim = gp('imu_tilt'), gp('imu_tilt_tau'), gp('imu_tilt_limit')
        self.imu_hist = deque(maxlen=200)          # (t, fast roll, fast pitch)
        self.imu_lp = None
        self.fast = (0.0, 0.0)                     # per-frame (pitch, roll) correction
        self.yolo = None
        if gp('detect'):
            from ultralytics import YOLO
            w = os.path.expanduser(gp('yolo_weights'))
            eng = os.path.splitext(w)[0] + '.engine'
            self.yolo = YOLO(eng if os.path.exists(eng) else w, task='detect')
            self.get_logger().info(f'YOLO: {eng if os.path.exists(eng) else w}')

        self.K = None
        self.R0 = self.t = None        # nominal camera_optical_frame -> base rotation / translation
        self.dpitch = self.droll = 0.0
        self.R = None
        self.rays = None
        self.last_fit = None
        self.frame_n = 0
        self.timing = []
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST)
        self.create_subscription(CameraInfo, '/camera/camera_info', self.on_info, qos)
        self.create_subscription(Image, '/camera/image_raw', self.on_image, qos)
        if self.imu_tilt:
            self.create_subscription(Imu, '/imu/data', self.on_imu, 50)
        pub = self.create_publisher
        self.pub_depth = pub(Image, '/perception/depth', 5)
        self.pub_info = pub(CameraInfo, '/perception/camera_info', 5)
        self.pub_obs = pub(PointCloud2, '/perception/obstacles', 5)
        self.pub_gnd = pub(PointCloud2, '/perception/ground', 5)
        self.pub_pts = pub(PointCloud2, '/perception/points', 5)
        self.pub_dyn = pub(PointCloud2, '/perception/dynamic', 5)
        self.pub_mov = pub(PointCloud2, '/perception/movers', 5)
        self.pub_objs = pub(Detection3DArray, '/perception/objects', 5)
        self.pub_mk = pub(MarkerArray, '/perception/object_markers', 5)
        self.pub_ann = pub(Image, '/perception/annotated', 2)
        # per-pixel class on the stride grid (0 unknown, 1 drivable ground, 2 obstacle), only when
        # subscribed - run_recorder uses it for the 'drivable ground' overlay
        self.pub_lbl = pub(Image, '/perception/labels', 2)
        self.pub_fit = pub(Float32MultiArray, '/perception/scale_fit', 5)
        self.info_msg = None
        self.border = None
        self.black_all = None
        self.border_n = 0
        self.get_logger().info('perception ready')

    # ------------------------------------------------------------------ geometry
    def on_info(self, msg):
        if self.K is None:
            self.K = np.array(msg.k).reshape(3, 3)
            self.size = (msg.height, msg.width)
        self.info_msg = msg

    def ensure_geometry(self, frame_id):
        if self.R0 is not None:
            return True
        if self.K is None:
            return False
        try:
            tf = self.tf_buffer.lookup_transform(self.base_frame, frame_id, rclpy.time.Time(),
                                                 timeout=Duration(seconds=0.1))
        except Exception as e:  # noqa: BLE001
            self.get_logger().info(f'waiting for TF {frame_id} -> {self.base_frame}: {e}', throttle_duration_sec=2.0)
            return False
        tr = tf.transform.translation
        self.set_geometry(quat_to_rot(tf.transform.rotation), np.array([tr.x, tr.y, tr.z]))
        return True

    def set_geometry(self, R0, t):
        self.R0, self.t = R0, t
        H, W = self.size
        fx, fy, cx, cy = self.K[0, 0], self.K[1, 1], self.K[0, 2], self.K[1, 2]
        u, v = np.meshgrid(np.arange(W), np.arange(H))
        self.rays = np.stack([(u - cx) / fx, (v - cy) / fy, np.ones((H, W))], -1)
        # fixed pixel sample for the floor fit: lower 55 % of the image, sparse grid
        vv, uu = np.mgrid[int(H * 0.45):H:6, 0:W:6]
        self.fit_rays = self.rays[vv.ravel(), uu.ravel()]
        self.fit_idx = (vv.ravel(), uu.ravel())
        self.set_tilt(0.0, 0.0)
        self.get_logger().info(f'camera {self.t[2]:.3f} m above {self.base_frame}, '
                               f'nominal pitch {math.degrees(math.asin(-self.R0[2, 2])):.1f} deg down')

    def rot_with(self, dpitch, droll):
        # optical frame: x right, y down, z forward. Pitch = about optical x, roll = about optical z.
        # + the per-frame IMU rocking (body nose down = camera looks down = +pitch; body right
        # side down = +roll; same signs as these offsets)
        fp, fr = self.fast
        return self.R0 @ rot_x(-(dpitch + fp)) @ rot_z(droll + fr)

    # ------------------------------------------------------------------ IMU rocking
    def on_imu(self, msg):
        q = msg.orientation
        roll = math.atan2(2 * (q.w * q.x + q.y * q.z), 1 - 2 * (q.x * q.x + q.y * q.y))
        pitch = math.asin(max(-1.0, min(1.0, 2 * (q.w * q.y - q.z * q.x))))
        t = msg.header.stamp.sec + 1e-9 * msg.header.stamp.nanosec
        if self.imu_lp is None:
            self.imu_lp = [t, roll, pitch]
        dt = min(max(t - self.imu_lp[0], 0.0), 0.2)
        a = dt / (self.imu_tau + dt)
        self.imu_lp = [t, self.imu_lp[1] + a * (roll - self.imu_lp[1]), self.imu_lp[2] + a * (pitch - self.imu_lp[2])]
        self.imu_hist.append((t, roll - self.imu_lp[1], pitch - self.imu_lp[2]))

    def fast_tilt(self, t):
        """High-passed (pitch, roll) of the body at time t (nearest IMU sample within 0.1 s)."""
        if not self.imu_tilt or not self.imu_hist:
            return 0.0, 0.0
        ts = [h[0] for h in self.imu_hist]
        i = bisect.bisect_left(ts, t)
        best = min((j for j in (i - 1, i) if 0 <= j < len(ts)), key=lambda j: abs(ts[j] - t))
        if abs(ts[best] - t) > 0.1:
            return 0.0, 0.0
        lim = self.imu_lim
        _, r, p = self.imu_hist[best]
        return max(-lim, min(lim, p)), max(-lim, min(lim, r))

    def set_tilt(self, dpitch, droll):
        self.dpitch, self.droll = dpitch, droll
        self.R = self.rot_with(dpitch, droll)

    # ------------------------------------------------------------------ floor fit
    def ground_depth(self, rays, R):
        dz = rays @ R[2]
        with np.errstate(divide='ignore', invalid='ignore'):
            return np.where(dz < -1e-6, -self.t[2] / dz, np.nan)

    def fit(self, qs, Zg, iters=50, rng=None):
        """RANSAC 1/Zg = a*q + b on floor candidates. Returns (a, b, inlier count, inlier mask)."""
        ok = np.isfinite(Zg) & (Zg > self.fit_rng[0]) & (Zg < self.fit_rng[1])
        if ok.sum() < 100:
            return None
        q, y = qs[ok], 1.0 / Zg[ok]
        rng = rng or np.random.default_rng(0)
        i = rng.integers(0, len(q), (iters, 2))
        dq = q[i[:, 0]] - q[i[:, 1]]
        good = np.abs(dq) > 1e-6
        a = np.where(good, (y[i[:, 0]] - y[i[:, 1]]) / np.where(good, dq, 1), -1)
        b = y[i[:, 0]] - a * q[i[:, 0]]
        res = np.abs(a[:, None] * q[None] + b[:, None] - y[None]) < self.fit_tol * y[None]
        res[a <= 0] = False
        n = res.sum(1)
        k = int(np.argmax(n))
        if n[k] < 50:
            return None
        inl = res[k]
        A = np.stack([q[inl], np.ones(inl.sum())], 1)
        aa, bb = np.linalg.lstsq(A, y[inl], rcond=None)[0]
        return aa, bb, int(n[k]), ok

    def update_tilt(self, q):
        qs = q[self.fit_idx]
        best = None
        steps = (-0.035, -0.0175, 0.0, 0.0175, 0.035)
        for dp in steps:
            for dr in (-0.0175, 0.0, 0.0175):
                P, Rr = self.dpitch + dp, self.droll + dr
                if abs(P) > self.tilt_limit or abs(Rr) > self.tilt_limit:
                    continue
                r = self.fit(qs, self.ground_depth(self.fit_rays, self.rot_with(P, Rr)), iters=40)
                score = (r[2] if r is not None else 0) / len(qs)
                if best is None or score > best[0]:
                    best = (score, P, Rr)
        if best and best[0] > 0.15:
            a = self.tilt_alpha
            self.set_tilt((1 - a) * self.dpitch + a * best[1], (1 - a) * self.droll + a * best[2])

    def metric(self, q):
        qs = q[self.fit_idx]
        r = self.fit(qs, self.ground_depth(self.fit_rays, self.R))
        now = time.time()
        frac = (r[2] / len(qs)) if r else 0.0
        if r is not None and r[0] > 0 and frac >= self.fit_min_frac:
            a, b = r[0], r[1]
            self.last_fit = (a, b, now)
        elif self.last_fit is not None and now - self.last_fit[2] < self.fit_hold:
            a, b = self.last_fit[:2]
        else:
            self.get_logger().warn(f'floor fit failed ({frac:.2f} of pixels) - no depth output',
                                   throttle_duration_sec=1.0)
            return None, (0.0, 0.0, frac, 0.0)
        inv = a * q + b
        with np.errstate(divide='ignore', invalid='ignore'):
            Z = np.where(inv > 1.0 / 30.0, 1.0 / inv, np.nan).astype(np.float32)
        return Z, (a, b, frac, 1.0)

    # ------------------------------------------------------------------ main loop
    def on_image(self, msg):
        if not self.ensure_geometry(msg.header.frame_id or 'camera_optical_frame'):
            return
        t0 = time.perf_counter()
        self.fast = self.fast_tilt(msg.header.stamp.sec + 1e-9 * msg.header.stamp.nanosec)
        self.set_tilt(self.dpitch, self.droll)
        img = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.width, 3)
        rgb = img if msg.encoding == 'rgb8' else img[..., ::-1]
        rgb = np.ascontiguousarray(rgb)
        q = self.depth(rgb)
        t1 = time.perf_counter()
        self.frame_n += 1
        if self.auto_tilt and self.frame_n % self.tilt_every == 1:
            self.update_tilt(q)
        Z, fit = self.metric(q)
        fitmsg = [float(v) for v in fit] + [self.dpitch, self.droll, float(self.fast[0]), float(self.fast[1])]
        self.pub_fit.publish(Float32MultiArray(data=fitmsg))
        if Z is None:
            return
        t2 = time.perf_counter()
        # the undistortion leaves black margins at the image edges: the depth model invents depth
        # there (it became a fake wall across the lane) - drop them, with a safety border
        # (a pixel counts as margin only if it was black in every one of the first 15 frames)
        if self.border_n < 15:
            black = rgb.max(axis=2) <= 8
            self.black_all = black if self.black_all is None else (self.black_all & black)
            self.border_n += 1
            seen = (~self.black_all).astype(np.uint8)
            self.border = cv2.erode(seen, np.ones((15, 15), np.uint8)) == 0
        Z = np.where(self.border, np.nan, Z)
        self.publish_geometry(msg, Z)
        t3 = time.perf_counter()
        dets = self.detect(rgb, Z, msg) if self.yolo is not None and self.frame_n % self.detect_every == 0 else []
        t4 = time.perf_counter()
        if self.pub_ann.get_subscription_count():
            self.publish_annotated(msg, rgb, Z, dets, fit)
        self.timing.append((t1 - t0, t2 - t1, t3 - t2, t4 - t3))
        if len(self.timing) >= 60:
            m = 1000 * np.mean(self.timing, axis=0)
            self.get_logger().info(
                f'perception {m.sum():.0f} ms/frame (depth {m[0]:.0f}, fit {m[1]:.0f}, clouds {m[2]:.0f}, '
                f'yolo {m[3]:.0f}); floor {fit[2]:.2f}, tilt correction pitch {math.degrees(self.dpitch):+.1f} '
                f'roll {math.degrees(self.droll):+.1f} deg')
            self.timing = []

    def publish_geometry(self, msg, Z):
        stamp = msg.header.stamp
        d = Image()
        d.header = msg.header
        d.height, d.width = Z.shape
        d.encoding, d.step = '32FC1', 4 * Z.shape[1]
        Zc = np.where(np.isfinite(Z) & (Z < self.max_range * 1.5), Z, 0.0).astype(np.float32)
        d.data = array.array('B', Zc.tobytes())
        self.pub_depth.publish(d)
        if self.info_msg is not None:
            info = self.info_msg
            info.header = msg.header
            self.pub_info.publish(info)

        s = self.stride
        Zs = Z[::s, ::s]
        rays = self.rays[::s, ::s]
        P = rays * Zs[..., None] @ self.R.T + self.t           # (rows, cols, 3) in base frame
        valid = np.isfinite(Zs) & (Zs > 0.05) & (np.hypot(P[..., 0], P[..., 1]) < self.max_range)
        obstacle, ground, hag = self.classify_terrain(P, valid)
        if self.pub_lbl.get_subscription_count():
            L = np.zeros(obstacle.shape, np.uint8)
            L[ground] = 1
            L[obstacle] = 2
            lm = Image()
            lm.header = msg.header
            lm.height, lm.width = L.shape
            lm.encoding, lm.step = 'mono8', L.shape[1]
            lm.data = array.array('B', L.tobytes())
            self.pub_lbl.publish(lm)
        self.pub_obs.publish(make_cloud(P[obstacle], self.base_frame, stamp))
        self.pub_gnd.publish(make_cloud(P[ground], self.base_frame, stamp))
        # RTAB-Map grid input: ground flattened to z=0, obstacles at their height above the
        # local ground - so its fixed height thresholds work on slopes too
        G = P[ground].copy()
        G[:, 2] = 0.0
        O = P[obstacle].copy()
        O[:, 2] = np.maximum(hag[obstacle], 0.15)
        self.pub_pts.publish(make_cloud(np.vstack([G, O]), self.base_frame, stamp))

    def classify_terrain(self, P, valid):
        """Terrain-relative obstacles, per image column from near (bottom) to far (top).

        The ground estimate follows the surface as long as it rises/falls gently (slope below
        `max_slope`), so ramps and sloped lanes stay drivable. A point is an obstacle when it is
        more than min_obstacle_height above the tracked ground AND the rise from the last ground
        point is steeper than max_slope (walls, kerbs, steps, objects); a drop of more than
        negative_obstacle_depth below it is a hole. Returns masks (obstacle, ground) and the
        height above local ground for every point.
        """
        rows, cols = valid.shape
        tan_max = math.tan(math.radians(32.0))
        r_all = np.hypot(P[..., 0], P[..., 1])
        gz = np.zeros(cols)                       # tracked ground height per column (starts at the floor plane)
        gr = np.zeros(cols)                       # range of that ground point
        obstacle = np.zeros((rows, cols), bool)
        ground = np.zeros((rows, cols), bool)
        hag = np.zeros((rows, cols))
        for i in range(rows - 1, -1, -1):         # bottom row = nearest
            v = valid[i]
            z, r = P[i, :, 2], r_all[i]
            dz = z - gz
            dr = np.maximum(r - gr, 0.0)              # true horizontal distance from the last ground point
            hag[i] = dz
            gentle = np.abs(dz) <= tan_max * dr + 0.01    # ramp/slope (1 cm depth-noise allowance)
            rise = ~gentle & (dz > self.h_min) & (dz < self.h_max)
            hole = ~gentle & (dz < -self.neg)
            obs = v & (rise | hole)
            gnd = v & gentle
            obstacle[i], ground[i] = obs, gnd
            # move the ground reference only after a real baseline (6 cm): otherwise a wall seen
            # as many tiny steps (each within the noise allowance) is "climbed" row by row
            step = gnd & (dr >= 0.06)
            gz = np.where(step, z, gz)
            gr = np.where(step, r, gr)
        return obstacle, ground, hag

    def detect(self, rgb, Z, msg):
        res = self.yolo.predict(rgb[..., ::-1], imgsz=(384, 640), conf=self.yolo_conf,
                                verbose=False, device=0)[0]
        names = res.names
        out, dyn, mov = [], [], []
        arr = Detection3DArray()
        arr.header.stamp, arr.header.frame_id = msg.header.stamp, self.base_frame
        mk = MarkerArray()
        clear = Marker()
        clear.action = Marker.DELETEALL
        mk.markers.append(clear)
        H, W = Z.shape
        for k, (box, c, cls) in enumerate(zip(res.boxes.xyxy.cpu().numpy(), res.boxes.conf.cpu().numpy(),
                                              res.boxes.cls.cpu().numpy().astype(int))):
            x1, y1, x2, y2 = box
            w, h = x2 - x1, y2 - y1
            u0, u1 = int(max(0, x1 + 0.3 * w)), int(min(W, x2 - 0.3 * w))
            v0, v1 = int(max(0, y1 + 0.3 * h)), int(min(H, y2 - 0.2 * h))
            patch = Z[v0:v1, u0:u1]
            patch = patch[np.isfinite(patch)]
            if patch.size < 4:
                continue
            dist = float(np.percentile(patch, 40))            # nearer half: background leaks in at edges
            ray = self.rays[min(H - 1, int((v0 + v1) / 2)), min(W - 1, int((u0 + u1) / 2))]
            pos = (ray / np.linalg.norm(ray) * dist) @ self.R.T + self.t
            width = float(w / self.K[0, 0] * dist)
            name = names[cls]
            out.append((name, float(c), dist, pos, (x1, y1, x2, y2)))

            det = Detection3D()
            det.header = arr.header
            hyp = ObjectHypothesisWithPose()
            hyp.hypothesis.class_id, hyp.hypothesis.score = name, float(c)
            hyp.pose.pose.position.x, hyp.pose.pose.position.y, hyp.pose.pose.position.z = map(float, pos)
            det.results.append(hyp)
            det.bbox.center = Pose()
            det.bbox.center.position = hyp.pose.pose.position
            det.bbox.center.orientation.w = 1.0
            det.bbox.size.x = det.bbox.size.y = width
            det.bbox.size.z = float(h / self.K[1, 1] * dist)
            det.id = f'{name}|{x1:.0f},{y1:.0f},{x2:.0f},{y2:.0f}'   # class | pixel box (run_recorder)
            arr.detections.append(det)

            m = Marker()
            m.header = arr.header
            m.ns, m.id, m.type = 'objects', k, Marker.TEXT_VIEW_FACING
            m.pose.position.x, m.pose.position.y, m.pose.position.z = float(pos[0]), float(pos[1]), 0.8
            m.pose.orientation.w = 1.0
            m.scale.z = 0.18
            m.color.r = m.color.g = m.color.a = 1.0
            m.text = f'{name} {dist:.1f} m'
            m.lifetime = Duration(seconds=0.5).to_msg()
            mk.markers.append(m)

            height = float(h / self.K[1, 1] * dist)
            cut = y1 < 3 or y2 > H - 3                                  # box touches top/bottom edge
            plausible = c >= DISC_CONF and (cut or height >= MIN_HEIGHT.get(name, 0.0))
            if name in DYNAMIC and not plausible:
                self.get_logger().info(f'ignoring {name} {c:.2f} at {dist:.1f} m (height {height:.2f} m): '
                                       'too unsure / wrong size - depth keeps it as an obstacle',
                                       throttle_duration_sec=5.0)
                m.text += ' ?'
            if name in DYNAMIC and plausible and dist < self.max_range + 1.0:
                rad = max(DYNAMIC[name], width / 2)
                ang = np.linspace(0, 2 * np.pi, 24, endpoint=False)
                ring = [(pos[0], pos[1], z) for z in (0.2, 0.6)]      # centre too (the legs)
                for rr in (rad * 0.5, rad):
                    for z in (0.2, 0.6):
                        ring += [(pos[0] + rr * math.cos(a), pos[1] + rr * math.sin(a), z) for a in ang]
                dyn += ring
                if name in MOVERS:
                    mov += ring
        self.pub_objs.publish(arr)
        self.pub_mk.publish(mk)
        self.pub_dyn.publish(make_cloud(np.array(dyn, np.float32).reshape(-1, 3), self.base_frame, msg.header.stamp))
        self.pub_mov.publish(make_cloud(np.array(mov, np.float32).reshape(-1, 3), self.base_frame, msg.header.stamp))
        return out

    def publish_annotated(self, msg, rgb, Z, dets, fit):
        img = np.ascontiguousarray(rgb[..., ::-1])
        for name, c, dist, pos, (x1, y1, x2, y2) in dets:
            col = (0, 140, 255) if name in DYNAMIC else (0, 220, 0)
            cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), col, 2)
            cv2.putText(img, f'{name} {dist:.1f}m', (int(x1) + 3, max(15, int(y1) - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 2)
        H, W = Z.shape
        dz = np.nan_to_num(Z, nan=self.max_range)
        col = cv2.applyColorMap((np.clip(dz / self.max_range, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
        inset = cv2.resize(col, (W // 3, H // 3))
        img[:H // 3, W - W // 3:] = inset
        cv2.putText(img, f'floor {fit[2]:.2f}  pitch {math.degrees(self.dpitch):+.1f}', (5, H - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        out = Image()
        out.header = msg.header
        out.height, out.width, out.encoding, out.step = H, W, 'bgr8', 3 * W
        out.data = array.array('B', img.tobytes())
        self.pub_ann.publish(out)


def main():
    rclpy.init()
    node = PerceptionNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
