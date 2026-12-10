#!/usr/bin/env python3
"""Send the rover to a goal and report the result.

    ros2 run rover4ws_pvc go.py X Y            # map frame, metres (x = forward at start, y = left)
    ros2 run rover4ws_pvc go.py --rel 1.5 0    # relative to the rover's current pose/heading
Uses goal_manager's safe_navigate_to_pose (snaps goals that are inside obstacles).
"""
import argparse
import math
import sys
import time

import rclpy
from nav2_msgs.action import NavigateToPose
from rclpy.action import ActionClient
from rclpy.node import Node
from tf2_ros import Buffer, TransformListener


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('x', type=float)
    ap.add_argument('y', type=float)
    ap.add_argument('--rel', action='store_true')
    ap.add_argument('--timeout', type=float, default=180.0)
    ap.add_argument('--action', default='safe_navigate_to_pose')
    a = ap.parse_args(rclpy.utilities.remove_ros_args(sys.argv)[1:])
    rclpy.init()
    n = Node('go')
    tfb = Buffer()
    TransformListener(tfb, n)
    x, y = a.x, a.y
    if a.rel:
        t0 = time.time()
        while time.time() - t0 < 5:
            rclpy.spin_once(n, timeout_sec=0.1)
            try:
                tf = tfb.lookup_transform('map', 'base_footprint', rclpy.time.Time())
                break
            except Exception:  # noqa: BLE001
                continue
        else:
            sys.exit('no map->base_footprint TF')
        q = tf.transform.rotation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        px, py = tf.transform.translation.x, tf.transform.translation.y
        x, y = px + a.x * math.cos(yaw) - a.y * math.sin(yaw), py + a.x * math.sin(yaw) + a.y * math.cos(yaw)
    ac = ActionClient(n, NavigateToPose, a.action)
    if not ac.wait_for_server(timeout_sec=30):
        sys.exit(f'{a.action} not available')
    g = NavigateToPose.Goal()
    g.pose.header.frame_id = 'map'
    g.pose.header.stamp = n.get_clock().now().to_msg()
    g.pose.pose.position.x, g.pose.pose.position.y = x, y
    g.pose.pose.orientation.w = 1.0
    print(f'goal ({x:.2f}, {y:.2f}) in map', flush=True)
    t0 = time.time()
    fut = ac.send_goal_async(g, feedback_callback=lambda fb: None)
    rclpy.spin_until_future_complete(n, fut, timeout_sec=10)
    gh = fut.result()
    if gh is None or not gh.accepted:
        sys.exit('goal rejected')
    rf = gh.get_result_async()
    while not rf.done():
        rclpy.spin_once(n, timeout_sec=0.2)
        if time.time() - t0 > a.timeout:
            gh.cancel_goal_async()
            sys.exit('TIMEOUT - goal cancelled')
    st = rf.result().status
    print(f'result status {st} ({"SUCCEEDED" if st == 4 else "FAILED"}) in {time.time() - t0:.0f} s')
    sys.exit(0 if st == 4 else 1)


if __name__ == '__main__':
    main()
