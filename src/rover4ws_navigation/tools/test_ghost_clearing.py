"""Offline test (2026-12-09) of the two ghost-obstacle fixes, on the real local_map_node /
freespace_node code (ROS replaced by stubs):
  1. a person standing in front of the rover must not leave long-lived static obstacle cells
  2. a remembered obstacle cell in the blind strip at the bumper is cleared when the camera sees
     ground right below it ("see-through"), but NOT when something stands there
python3 test_ghost_clearing.py   (from tools/)
"""
import math
import sys
import types
import unittest
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np

SCRIPTS = Path(__file__).resolve().parent.parent / 'scripts'
# stub the ROS modules the scripts import
for name in ('rclpy', 'rclpy.node', 'rclpy.qos', 'rclpy.time', 'geometry_msgs.msg', 'nav_msgs.msg', 'sensor_msgs.msg',
             'std_srvs.srv', 'tf2_ros', 'geometry_msgs', 'nav_msgs', 'sensor_msgs', 'std_srvs'):
    sys.modules.setdefault(name, types.ModuleType(name))
q = sys.modules['rclpy.qos']
q.HistoryPolicy = q.ReliabilityPolicy = NS(KEEP_LAST=0, BEST_EFFORT=0)
q.QoSProfile = lambda **k: None
sys.modules['rclpy.node'].Node = object
for m, names in (('geometry_msgs.msg', ['PolygonStamped', 'Point32']), ('nav_msgs.msg', ['OccupancyGrid']),
                 ('sensor_msgs.msg', ['PointCloud2']), ('std_srvs.srv', ['Trigger']), ('tf2_ros', ['Buffer', 'TransformListener'])):
    for n in names:
        setattr(sys.modules[m], n, object)
sys.path.insert(0, str(SCRIPTS))
import freespace_node as FS  # noqa: E402
import local_map_node as LM  # noqa: E402


def cloud(points):
    P = np.asarray(points, np.float32).reshape(-1, 3)
    return NS(width=len(P), height=1, point_step=12, data=P.tobytes(), header=None)


def stamp(t):
    return NS(sec=int(t), nanosec=int((t % 1) * 1e9))


class Map(LM.LocalMap):
    def __init__(self, mover_mask=0.7):
        self.res, self.n = 0.05, 160
        self.free_mem, self.drv_mem = 40.0, 180.0
        self.occ_min, self.occ_per_hit, self.occ_max = 2.0, 4.0, 150.0
        self.ghost_life, self.ghost_hits, self.dyn_decay = 2.5, 4, 1.5
        self.mark_range, self.min_far, self.min_near, self.confirm = 4.5, 2, 3, 1.5
        self.min_mark, self.mover_mask = 0.62, mover_mask
        shape = (self.n, self.n)
        for a in ('t_free', 't_drv', 't_occ', 't_hit', 't_dyn', 't_mov'):
            setattr(self, a, np.full(shape, LM.NEVER))
        self.n_occ = np.zeros(shape, np.float32)
        self.origin = np.array([-4.0, -4.0])
        self.recenter = lambda x, y: None

    def occ_at(self, x, y, t, r=0.12):
        """any obstacle cell within r m of (x, y) at time t"""
        cx = self.origin[0] + (np.arange(self.n) + 0.5) * self.res
        cy = self.origin[1] + (np.arange(self.n) + 0.5) * self.res
        near = (cx[None, :] - x) ** 2 + (cy[:, None] - y) ** 2 <= r * r
        return bool((self.occupied_now(t) & near).any())


I = np.eye(3)                         # rover at the odom origin, facing +x
CAM = np.array([0.22, 0.0])           # camera foot in base_footprint


def person_points(x, y):
    """depth points on a person's legs (2 legs, 0.1-0.6 m high)"""
    pts = []
    for ly in (y - 0.15, y - 0.05, y + 0.05, y + 0.15):   # legs near the centre and off it
        for z in np.linspace(0.1, 0.6, 6):
            for dx in (-0.03, 0.0, 0.03):
                pts.append((x + dx, ly, z))
    return pts


def disc(x, y, r=0.45):
    a = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    return [(x + rr * math.cos(t), y + rr * math.sin(t), z) for rr in (r / 2, r) for t in a for z in (0.2, 0.6)]


class PersonTest(unittest.TestCase):
    def stand(self, m, seconds=10.0, detect=True):
        t = 100.0
        while t < 100.0 + seconds:
            if detect:
                m.mark_dyn(NS(width=1, height=1, point_step=12, data=cloud(disc(0.9, 0.0)).data,
                              header=NS(stamp=stamp(t))), I, m.t_mov)
            m.mark_obs(NS(width=1, height=1, point_step=12, data=cloud(person_points(0.9, 0.0)).data,
                          header=NS(stamp=stamp(t))), I)
            t += 0.14
        return t

    def test_person_leaves_no_static_obstacle(self):
        m = Map()
        t = self.stand(m)
        self.assertFalse(m.occ_at(0.9, -0.1, t), 'static evidence from a detected person')
        self.assertFalse(m.occ_at(0.9, -0.1, t + 2.0))

    def test_old_behaviour_person_stays_long(self):
        m = Map(mover_mask=0.0)              # = before 2026-12-09
        t = self.stand(m)
        self.assertTrue(m.occ_at(0.9, -0.1, t + 60.0), 'expected the old code to keep the person ~150 s')

    def test_undetected_person_still_an_obstacle(self):
        m = Map()
        t = self.stand(m, seconds=2.0, detect=False)   # YOLO missed it: depth still marks it
        self.assertTrue(m.occ_at(0.9, -0.1, t))


class SeeThroughTest(unittest.TestCase):
    def fan(self, ground, obstacles, see_through):
        edges, inner, radii = FS.free_space_fan(np.asarray(ground, np.float32).reshape(-1, 3),
                                                np.asarray(obstacles, np.float32).reshape(-1, 3),
                                                CAM, 1.75, 4.0, 1.0, 1.2)
        if see_through > 0:
            inner = np.where((radii > 0) & (inner <= see_through), 0.0, inner)
        pts = FS.fan_polygon(edges, inner, radii, CAM)
        return NS(polygon=NS(points=[NS(x=x, y=y) for x, y in pts]), header=NS(stamp=stamp(200.0)))

    def ground(self, r0=0.33):
        """camera sees ground from r0 (bottom of the image) to 3 m in every bearing"""
        pts = []
        for b in np.radians(np.arange(-49.5, 50, 1.0)):
            for r in np.arange(r0, 3.0, 0.08):
                pts.append((CAM[0] + r * math.cos(b), r * math.sin(b), 0.0))
        return pts

    def ghost_map(self):
        m = Map()
        c = m.to_cells(np.array([[0.50, 0.0], [0.50, 0.05]]))  # remembered cells 6 cm in front of the bumper
        for cx, cy in c:
            m.t_occ[cy, cx], m.n_occ[cy, cx] = 199.0, 40.0
        return m

    def test_blind_strip_cleared_when_ground_visible(self):
        m = self.ghost_map()
        self.assertTrue(m.occ_at(0.50, 0.0, 200.0))
        m.mark_free(self.fan(self.ground(), [], 0.45), I)
        self.assertFalse(m.occ_at(0.50, 0.0, 200.1), 'see-through should clear the bumper strip')

    def test_old_behaviour_never_cleared(self):
        m = self.ghost_map()
        m.mark_free(self.fan(self.ground(), [], 0.0), I)
        self.assertTrue(m.occ_at(0.50, 0.0, 200.1))

    def test_real_obstacle_at_bumper_not_cleared(self):
        m = self.ghost_map()
        wheel = [(0.50, y, z) for y in np.arange(-0.12, 0.13, 0.02) for z in (0.05, 0.15, 0.25)]
        # the wheel hides the ground behind it in its bearings: no ground points there
        g = [p for p in self.ground() if not (abs(math.atan2(p[1], p[0] - CAM[0])) < math.atan2(0.14, 0.28))]
        m.mark_free(self.fan(g, wheel, 0.45), I)
        self.assertTrue(m.occ_at(0.50, 0.0, 200.1), 'a real obstacle at the bumper must stay')


if __name__ == '__main__':
    unittest.main(verbosity=2)
