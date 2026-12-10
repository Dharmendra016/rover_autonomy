#!/usr/bin/env python3
"""
Send the rover a goal from the command line (no RViz needed).

Relative to where the rover is NOW (most useful on the real rover):
  ros2 run rover4ws_rgb_navigation go_to.py --forward 3            # 3 m straight ahead
  ros2 run rover4ws_rgb_navigation go_to.py --forward 4 --left 1.5 # 4 m ahead, 1.5 m to the left
  ros2 run rover4ws_rgb_navigation go_to.py --forward 2 --right 1 --heading -30
      (--heading: final direction in degrees relative to the current heading, + = left)

Absolute, in the odom frame (origin = where the rover was when the stack started,
x = forward at start, y = left at start):
  ros2 run rover4ws_rgb_navigation go_to.py --x 5 --y 2

The goal goes through the goal manager (action `safe_navigate_to_pose`), so goals too close to
obstacles are moved to the nearest safe spot and backward-pointing headings are fixed.
Ctrl-C cancels the goal (the rover stops).
"""
import argparse
import math
import sys

import rclpy
from nav2_msgs.action import NavigateToPose
from rclpy.action import ActionClient
from rclpy.node import Node
from tf2_ros import Buffer, TransformListener


def yaw_of(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--forward', type=float, help='metres ahead of the rover (negative = behind)')
    ap.add_argument('--left', type=float, default=0.0, help='metres to the left')
    ap.add_argument('--right', type=float, default=0.0, help='metres to the right')
    ap.add_argument('--heading', type=float, default=None,
                    help='final heading, degrees relative to the current heading (+ = left)')
    ap.add_argument('--x', type=float, help='absolute odom x (m)')
    ap.add_argument('--y', type=float, default=0.0, help='absolute odom y (m)')
    ap.add_argument('--yaw', type=float, default=None, help='absolute odom heading (degrees)')
    args, _ = ap.parse_known_args()
    if args.forward is None and args.x is None:
        ap.error('give --forward [--left/--right] (relative) or --x [--y] (absolute)')

    rclpy.init()
    n = Node('go_to')
    tfb = Buffer()
    TransformListener(tfb, n)
    pose = None
    for _ in range(50):                                  # up to 5 s for TF
        rclpy.spin_once(n, timeout_sec=0.1)
        try:
            t = tfb.lookup_transform('odom', 'base_footprint', rclpy.time.Time())
            pose = (t.transform.translation.x, t.transform.translation.y, yaw_of(t.transform.rotation))
            break
        except Exception:  # noqa: BLE001
            continue
    if pose is None:
        print('No odom -> base_footprint transform. Is the rover stack running?')
        sys.exit(1)
    rx, ry, rth = pose

    if args.forward is not None:
        f, l = args.forward, args.left - args.right
        gx = rx + f * math.cos(rth) - l * math.sin(rth)
        gy = ry + f * math.sin(rth) + l * math.cos(rth)
        gyaw = rth + math.radians(args.heading) if args.heading is not None else math.atan2(gy - ry, gx - rx)
    else:
        gx, gy = args.x, args.y
        gyaw = math.radians(args.yaw) if args.yaw is not None else math.atan2(gy - ry, gx - rx)

    client = ActionClient(n, NavigateToPose, 'safe_navigate_to_pose')
    print('waiting for the navigation stack ...')
    if not client.wait_for_server(timeout_sec=15.0):
        print('safe_navigate_to_pose not available - is the rover stack running?')
        sys.exit(1)
    goal = NavigateToPose.Goal()
    goal.pose.header.frame_id = 'odom'
    goal.pose.pose.position.x, goal.pose.pose.position.y = float(gx), float(gy)
    goal.pose.pose.orientation.z, goal.pose.pose.orientation.w = math.sin(gyaw / 2), math.cos(gyaw / 2)
    print(f'rover at ({rx:.2f}, {ry:.2f}, {math.degrees(rth):.0f} deg) -> goal ({gx:.2f}, {gy:.2f}, '
          f'{math.degrees(gyaw):.0f} deg), {math.hypot(gx - rx, gy - ry):.2f} m away')

    def feedback(f):
        print(f'  distance remaining {f.feedback.distance_remaining:.2f} m', end='\r', flush=True)

    fut = client.send_goal_async(goal, feedback_callback=feedback)
    rclpy.spin_until_future_complete(n, fut)
    handle = fut.result()
    if not handle.accepted:
        print('goal rejected')
        sys.exit(1)
    res = handle.get_result_async()
    try:
        rclpy.spin_until_future_complete(n, res)
    except KeyboardInterrupt:
        print('\ncancelling goal ...')
        c = handle.cancel_goal_async()
        rclpy.spin_until_future_complete(n, c, timeout_sec=3.0)
        sys.exit(130)
    status = res.result().status
    print('\n' + {4: 'REACHED', 5: 'CANCELED', 6: 'FAILED'}.get(status, f'status {status}'))
    rclpy.shutdown()


if __name__ == '__main__':
    main()
