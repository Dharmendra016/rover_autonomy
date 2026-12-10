"""Offline regression tests: execute the real controller methods without ROS nodes or motors.

Usage: python3 test_navigator_recovery.py /path/to/pvc_navigator.py
Only the ROS imports/Node base are replaced. Geometry uses real numpy/OpenCV.
"""
import ast
import math
import sys
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import cv2
import numpy as np

source = Path(sys.argv.pop(1))
tree = ast.parse(source.read_text())
ns = dict(math=math, time=time, np=np, cv2=cv2, Node=object, SHADOW_KEEP_OUT=1.0)
exec(compile(ast.Module(body=[n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))],
                        type_ignores=[]), str(source), 'exec'), ns)
Navigator = ns['Navigator']
wrap = ns['wrap']


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        self.clock = patch.object(time, 'time', return_value=100.0)
        self.now = self.clock.start()
        self.addCleanup(self.clock.stop)
        self.n = n = Navigator.__new__(Navigator)
        init = next(x for x in tree.body if isinstance(x, ast.ClassDef)).body
        method = next(x for x in init if isinstance(x, ast.FunctionDef) and x.name == '__init__')
        n.P = {}
        for x in ast.walk(method):
            if isinstance(x, ast.Call) and isinstance(x.func, ast.Name) and x.func.id == 'p':
                try:
                    n.P[ast.literal_eval(x.args[0])] = ast.literal_eval(x.args[1])
                except (ValueError, TypeError):
                    pass
        n.P.update(stuck_time=12.0, progress_timeout=180.0)
        n.lock = threading.Lock()
        n.outcome = None
        n.reset_episode()
        n.goal = NS(header=NS(frame_id='map'), pose=NS(position=NS(x=1., y=3.)))
        n.grid = (np.zeros((4, 4), dtype=np.int8), np.array([0., 0.]), .05, 'odom', 100., None)
        n.base = 'base'
        n.tf2d = Mock(return_value=(0., 0., 0.))
        n.carrot = Mock(return_value=((1., 3.), None))
        n.get_logger = Mock(return_value=Mock())
        n.motor_cmd = n.meas = (0., 0.)
        n.link_seen = False
        n.drive_t = 0.
        n.spin_block = {1.: 0., -1.: 0.}
        n.t_nomove = None
        n.outline_pad = n.outline_bare = n.outline_spin_pad = np.zeros((1, 2))
        n.outline = n.outline_pad
        n.body_world = Mock(return_value=(np.zeros((1, 1)), np.zeros((1, 1))))
        n.lookup = Mock(return_value=np.zeros((1, 1)))
        n.scan_headings = Mock(return_value=(np.array([3.]), np.array([3.])))
        n.headings = np.array([0.])          # one heading, matching scan_headings above
        n.unvisited_bonus = Mock(return_value=np.zeros(1))
        n.spin_limits = Mock(return_value=(math.pi, math.pi))
        n.track_path = Mock(return_value=(0., 0.))
        n.arc = Mock(return_value=(np.array([0.]), np.array([0.]), np.array([0.])))
        n.free_along = Mock(return_value=.55)
        n.publish_arrow = Mock()



class ControllerTests(RecoveryTests):
    def advance(self, t):
        self.now.return_value = t
        self.n.grid = (*self.n.grid[:4], t, None)

    def test_escape_does_not_refresh_progress_deadline(self):
        n = self.n
        n.best_d = math.sqrt(10)
        self.advance(113.)
        cmd, _ = n.decide()
        self.assertLess(cmd[0], 0.)
        self.assertEqual(n.t_progress, 100.)
        self.assertEqual(n.next_escape, 125.)

    def test_repeated_escapes_eventually_hit_hard_deadline(self):
        n = self.n
        n.best_d = math.sqrt(10)
        n.P['max_backups_without_progress'] = 100
        for t in range(113, 280, 13):
            self.advance(t)
            n.mode = 'CHOOSE'
            n.decide()
        self.advance(281.)
        self.assertEqual(n.decide()[0], (0., 0.))
        self.assertEqual(n.outcome, 'aborted: no progress')

    def test_stale_map_does_not_bypass_deadline(self):
        self.n.grid = None
        self.now.return_value = 281.
        self.assertEqual(self.n.decide()[0], (0., 0.))
        self.assertEqual(self.n.outcome, 'aborted: no progress')

    def test_fourth_backup_aborts_without_progress(self):
        for _ in range(3):
            self.assertTrue(self.n.start_backup((0., 0., 0.), 'test'))
        self.assertFalse(self.n.start_backup((0., 0., 0.), 'test'))
        self.assertEqual(self.n.outcome, 'aborted: backup limit without goal progress')
        self.assertEqual(self.n.decide()[0], (0., 0.))

    def test_actual_goal_progress_resets_backup_budget(self):
        self.n.best_d = 4.
        self.n.backups_without_progress = 3
        self.n.decide()
        self.assertEqual(self.n.backups_without_progress, 0)
        self.assertAlmostEqual(self.n.best_d, math.sqrt(10))

    def test_backup_stalled_odometry_is_bounded(self):
        self.n.start_backup((0., 0., 0.), 'test')
        self.now.return_value = 109.
        # 2026-12-09: a back-up past its deadline ends (decide again), it does not abort the goal
        self.assertIsNone(self.n.backup_step((0., 0., 0.)))
        self.assertIsNone(self.n.backup_from)
        self.assertIsNone(self.n.outcome)

    def test_backup_stops_when_rear_becomes_blocked(self):
        self.n.start_backup((0., 0., 0.), 'test')
        self.n.free_along.return_value = 0.
        self.assertIsNone(self.n.backup_step((0., 0., 0.)))

    def test_right_turn_overshoot_finishes_instead_of_full_circle(self):
        n = self.n
        n.start_turn((0., 0., 0.), -.3, math.pi, math.pi)
        self.assertEqual(n.turn_step((0., 0., -.5), 101.), 'complete')

    def test_left_turn_overshoot_finishes(self):
        n = self.n
        n.start_turn((0., 0., 0.), .3, math.pi, math.pi)
        self.assertEqual(n.turn_step((0., 0., .5), 101.), 'complete')

    def test_yaw_wrap_does_not_reverse_progress(self):
        n = self.n
        n.start_turn((0., 0., 3.), .5, math.pi, math.pi)
        self.assertEqual(n.turn_step((0., 0., wrap(3.6)), 101.), 'complete')

    def test_long_way_turn_does_not_finish_early(self):
        n = self.n
        n.start_turn((0., 0., 0.), 2.5, 0., 4.)
        self.assertEqual(n.spin_dir, -1.)
        self.assertEqual(n.turn_step((0., 0., -1.), 101.), 'turning')
        self.assertEqual(n.turn_step((0., 0., -2.), 102.), 'turning')
        self.assertEqual(n.turn_step((0., 0., wrap(-3.9)), 103.), 'complete')

    def test_turn_timeout_stops_stalled_spin(self):
        self.n.start_turn((0., 0., 0.), 1., math.pi, math.pi)
        self.assertEqual(self.n.turn_step((0., 0., 0.), 131.), 'expired')

    def test_replanned_carrot_cannot_extend_old_right_turn(self):
        n = self.n
        del n.track_path
        n.start_turn((0., 0., 0.), -.3, math.pi, math.pi)
        n.turn_src = 'path'
        n.path = (None, 100., 'odom')
        # A replan now points left, as in the recording at ~35 seconds.
        xy = np.array([[0., 0.], [-.5, .9], [1., 3.]])
        n.path_in = Mock(return_value=xy)
        n.path_clear = Mock(return_value=True)
        info = {}
        cmd = n.track_path((0., 0., -.5), 3., math.pi, math.pi, info, 101.)
        self.assertEqual(cmd, (0., 0.))
        self.assertEqual(n.mode, 'CHOOSE')
        self.assertEqual(info['why'], 'turn complete: reassessing')


if __name__ == '__main__':
    unittest.main(verbosity=2)
