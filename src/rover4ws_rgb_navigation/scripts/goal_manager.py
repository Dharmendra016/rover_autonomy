#!/usr/bin/env python3
"""
Goal manager between the operator and the navigator (Nav2 bt_navigator or the arc planner).

Why it exists - the "keeps rotating near the goal" problem:
  * A goal clicked right next to an obstacle cannot be reached by the robot's centre (the
    footprint + safety buffer do not fit). The global planner then plans to a nearby point,
    but the goal checker still demands the exact spot, so the robot circles / re-tries.
  * A goal arrow pointing against the direction of travel makes the car-like planner plan
    a loop to arrive with that heading.

What it does:
  1. Goal too close to obstacles (global costmap cost >= `max_goal_cost`) -> moved to the
     nearest safe cell within `snap_radius` (logged).
  2. Heading more than `max_heading_diff` off the approach direction -> approach direction.
  3. Forwards the goal to `navigate_to_pose`. If navigation fails but the robot is within
     `close_enough` of the goal, the goal counts as reached ("as close as safely possible").

Inputs:  /goal_pose_rviz (RViz), action `safe_navigate_to_pose` (scripts, same type as Nav2's)
Output:  action client of `navigate_to_pose`
"""
import math
import threading
import time

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from nav2_msgs.action import NavigateToPose
from nav_msgs.msg import OccupancyGrid
from rclpy.action import ActionClient, ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from tf2_ros import Buffer, TransformListener


def yaw_of(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


class GoalManager(Node):

    def __init__(self):
        super().__init__('goal_manager')
        p = self.declare_parameter
        p('max_heading_diff', math.radians(60.0))
        p('max_goal_cost', 50)        # OccupancyGrid scale 0..100 (inflation ~ distance to obstacle)
        p('snap_radius', 1.2)         # m
        p('close_enough', 0.75)       # m - accept a failed navigation this close to the goal
        # Goals must stay inside the rolling global costmap (half its width minus a margin):
        # Smac 2D in Humble wraps an out-of-window goal to the OPPOSITE edge and drives there
        # (sim 2026-12-03: goal 8 m ahead in a 16 m window -> rover drove 8 m backwards).
        p('max_goal_distance', 18.0)  # m
        gp = lambda n: self.get_parameter(n).value  # noqa: E731
        self.max_diff, self.max_cost = gp('max_heading_diff'), gp('max_goal_cost')
        self.snap_radius, self.close_enough = gp('snap_radius'), gp('close_enough')
        self.max_goal_dist = gp('max_goal_distance')

        cb = ReentrantCallbackGroup()
        self.costmap = None
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        q = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(OccupancyGrid, '/global_costmap/costmap',
                                 lambda m: setattr(self, 'costmap', m), q, callback_group=cb)
        self.create_subscription(PoseStamped, '/goal_pose_rviz', self.on_rviz_goal, 5,
                                 callback_group=cb)
        self.nav = ActionClient(self, NavigateToPose, 'navigate_to_pose', callback_group=cb)
        self.server = ActionServer(self, NavigateToPose, 'safe_navigate_to_pose', self.execute,
                                   goal_callback=lambda g: GoalResponse.ACCEPT,
                                   cancel_callback=lambda g: CancelResponse.ACCEPT,
                                   callback_group=cb)
        self.lock = threading.Lock()
        self.active = None            # nav2 goal handle of the current goal
        self.get_logger().info('goal_manager ready (/goal_pose_rviz, safe_navigate_to_pose)')

    # ------------------------------------------------------------------ goal fixing
    def robot_xy(self, frame):
        try:
            t = self.tf_buffer.lookup_transform(frame, 'base_footprint', rclpy.time.Time())
            return t.transform.translation.x, t.transform.translation.y
        except Exception:  # noqa: BLE001
            return None

    def cost_at(self, x, y):
        m = self.costmap
        ix = int((x - m.info.origin.position.x) / m.info.resolution)
        iy = int((y - m.info.origin.position.y) / m.info.resolution)
        if 0 <= ix < m.info.width and 0 <= iy < m.info.height:
            return m.data[iy * m.info.width + ix]
        return -1

    def snap(self, x, y):
        """Nearest cell within snap_radius whose cost is below max_goal_cost (unknown is ok)."""
        m = self.costmap
        if m is None:
            return x, y, 0.0
        c = self.cost_at(x, y)
        if c < self.max_cost:                      # free or unknown (-1)
            return x, y, 0.0
        res = m.info.resolution
        grid = np.array(m.data, np.int16).reshape(m.info.height, m.info.width)
        ox, oy = m.info.origin.position.x, m.info.origin.position.y
        r = int(self.snap_radius / res)
        cx, cy = int((x - ox) / res), int((y - oy) / res)
        x0, x1 = max(cx - r, 0), min(cx + r + 1, m.info.width)
        y0, y1 = max(cy - r, 0), min(cy + r + 1, m.info.height)
        sub = grid[y0:y1, x0:x1]
        yy, xx = np.mgrid[y0:y1, x0:x1]
        d = np.hypot(xx - cx, yy - cy) * res
        ok = (sub < self.max_cost) & (d <= self.snap_radius)
        # prefer known-free cells: unknown cells count as 0.3 m farther
        d = d + 0.3 * (sub < 0)
        if not ok.any():
            return x, y, 0.0
        i = np.argmin(np.where(ok, d, np.inf))
        nx, ny = ox + (xx.ravel()[i] + 0.5) * res, oy + (yy.ravel()[i] + 0.5) * res
        return nx, ny, math.hypot(nx - x, ny - y)

    def fix_goal(self, goal):
        frame = goal.header.frame_id or 'odom'
        goal.header.frame_id = frame
        x, y = goal.pose.position.x, goal.pose.position.y
        nx, ny, moved = self.snap(x, y)
        if moved > 0:
            goal.pose.position.x, goal.pose.position.y = nx, ny
            self.get_logger().info(f'goal ({x:.2f}, {y:.2f}) is too close to an obstacle - moved '
                                   f'{moved:.2f} m to ({nx:.2f}, {ny:.2f})')
        rob = self.robot_xy(frame)
        if rob is not None and math.hypot(nx - rob[0], ny - rob[1]) > 0.5:
            approach = math.atan2(ny - rob[1], nx - rob[0])
            asked = yaw_of(goal.pose.orientation)
            diff = abs((asked - approach + math.pi) % (2 * math.pi) - math.pi)
            if diff > self.max_diff:
                goal.pose.orientation.x = goal.pose.orientation.y = 0.0
                goal.pose.orientation.z = math.sin(approach / 2)
                goal.pose.orientation.w = math.cos(approach / 2)
                self.get_logger().info(
                    f'goal heading {math.degrees(asked):.0f} deg is {math.degrees(diff):.0f} deg off '
                    f'the approach direction - using {math.degrees(approach):.0f} deg (car-like robot)')
        return goal

    # ------------------------------------------------------------------ forwarding
    def run_goal(self, goal, feedback_cb=None, cancelled=lambda: False):
        """Send to navigate_to_pose and wait. Returns 'succeeded' | 'close_enough' | 'failed' | 'canceled'."""
        goal = self.fix_goal(goal)
        rob = self.robot_xy(goal.header.frame_id)
        if rob is not None:
            dist = math.hypot(goal.pose.position.x - rob[0], goal.pose.position.y - rob[1])
            if dist > self.max_goal_dist:
                self.get_logger().error(
                    f'goal is {dist:.1f} m away - more than max_goal_distance {self.max_goal_dist:.1f} m '
                    f'(the global costmap window). Give a nearer waypoint.')
                return 'failed'
        if not self.nav.wait_for_server(timeout_sec=10.0):
            self.get_logger().error('navigate_to_pose not available')
            return 'failed'
        req = NavigateToPose.Goal()
        req.pose = goal
        fut = self.nav.send_goal_async(req, feedback_callback=feedback_cb)
        while not fut.done():
            time.sleep(0.05)
        handle = fut.result()
        if not handle.accepted:
            return 'failed'
        with self.lock:
            if self.active is not None:
                self.active.cancel_goal_async()
            self.active = handle
        res = handle.get_result_async()
        # Keep the accepted target fixed while navigation runs. Re-snapping an
        # unknown goal against each rolling costmap update made the destination
        # jump repeatedly as obstacles appeared/disappeared, causing goal chasing.
        while not res.done():
            if cancelled():
                handle.cancel_goal_async()
                return 'canceled'
            time.sleep(0.1)
        with self.lock:
            if self.active is handle:
                self.active = None
        status = res.result().status
        if status == 4:
            return 'succeeded'
        if status == 5:
            return 'canceled'
        rob = self.robot_xy(goal.header.frame_id)
        if rob is not None:
            d = math.hypot(goal.pose.position.x - rob[0], goal.pose.position.y - rob[1])
            if d <= self.close_enough:
                self.get_logger().info(f'navigation ended {d:.2f} m from the goal - accepted '
                                       '(as close as safely possible)')
                return 'close_enough'
            self.get_logger().warn(f'navigation failed {d:.2f} m from the goal')
        return 'failed'

    def on_rviz_goal(self, msg):
        threading.Thread(target=self.run_goal, args=(msg,), daemon=True).start()

    def execute(self, goal_handle):
        outcome = self.run_goal(goal_handle.request.pose,
                                feedback_cb=lambda f: goal_handle.publish_feedback(f.feedback),
                                cancelled=lambda: goal_handle.is_cancel_requested)
        if outcome in ('succeeded', 'close_enough'):
            goal_handle.succeed()
        elif outcome == 'canceled':
            goal_handle.canceled()
        else:
            goal_handle.abort()
        return NavigateToPose.Result()


def main():
    rclpy.init()
    node = GoalManager()
    ex = MultiThreadedExecutor(num_threads=4)
    ex.add_node(node)
    try:
        ex.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
