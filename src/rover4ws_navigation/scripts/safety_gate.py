#!/usr/bin/env python3
"""
Last software gate before the motors. Passes /cmd_vel_safe -> /cmd_vel unless:
  - perception is stale (no message on `perception_topic` for `perception_timeout`) -> SLOW:
    the AMB82 RTSP stream stalls ~1.3 s every ~21 s (real runs 2026-12-03); during such a gap
    the drivability map is at most ~2 s old and the governor still keeps the rover inside its
    known-free space, so motion continues at <= `stale_speed` / `stale_yaw` instead of stopping
    dead. Stale for longer than `stale_stop` -> STOP
    (Nav2's collision_monitor silently ignores stale sources, so it cannot catch this)
  - the IMU reports roll/pitch beyond `max_tilt` -> STOP
  - forward_stop:=true and obstacle points are inside the forward-stop box
    -> BLOCK_FORWARD: forward speed is set to 0, but turning on the spot and reversing still
       pass. For skid-steer robots: Nav2's collision_monitor "stop" zeroes turning too, so a
       robot that got close to something could never turn away from it.
States are published on /safety/state as GO / BLOCK_FORWARD / STOP_STALE_PERCEPTION / STOP_TILT.

The physical e-stop must cut motor power in hardware - it never depends on this node.
"""
import math

import numpy as np
import rclpy
from geometry_msgs.msg import Twist
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Imu, PointCloud2
from std_msgs.msg import String


class SafetyGate(Node):

    def __init__(self):
        super().__init__('safety_gate')
        p = self.declare_parameter
        p('perception_timeout', 0.5)
        p('stale_stop', 2.0)                             # s: stale this long -> full stop
        p('stale_speed', 0.15)                           # m/s allowed while stale < stale_stop
        p('stale_yaw', 0.35)                             # rad/s
        p('max_tilt', 0.35)  # rad, ~20 deg
        p('perception_topic', '/perception/obstacles')
        p('forward_stop', False)                         # skid steer: block forward only
        p('forward_stop_topics', ['/rgb/obstacles', '/rgb/dynamic'])
        p('forward_stop_x', [0.44, 0.84])                # m, box ahead of base_footprint (front bumper -> +0.40)
        p('forward_stop_half_width', 0.36)               # m
        p('forward_stop_min_points', 6)
        gp = lambda n: self.get_parameter(n).value  # noqa: E731
        self.timeout = gp('perception_timeout')
        self.stale_stop, self.stale_v, self.stale_w = gp('stale_stop'), gp('stale_speed'), gp('stale_yaw')
        self.max_tilt = gp('max_tilt')
        self.fwd_stop = gp('forward_stop')
        self.fx0, self.fx1 = gp('forward_stop_x')
        self.fhw = gp('forward_stop_half_width')
        self.fmin = gp('forward_stop_min_points')

        self.last_perception = None
        self.tilt = 0.0
        self.state = None
        self.front = {}                                  # topic -> (time, points in the box)

        qos = QoSProfile(depth=5, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.create_subscription(PointCloud2, gp('perception_topic'), self.on_perception, qos)
        if self.fwd_stop:
            for t in gp('forward_stop_topics'):
                self.create_subscription(PointCloud2, t, lambda m, t=t: self.on_front(m, t), qos)
        self.create_subscription(Imu, '/imu/data', self.on_imu, qos)
        self.create_subscription(Twist, 'cmd_vel_safe', self.on_cmd, 10)
        self.pub = self.create_publisher(Twist, 'cmd_vel', 10)
        self.state_pub = self.create_publisher(String, '/safety/state', 10)

    def on_perception(self, _msg):
        self.last_perception = self.get_clock().now()

    def on_front(self, msg, topic):
        """Count points of a base_footprint cloud inside the forward-stop box (0.05..1.5 m high)."""
        pts = np.frombuffer(msg.data, np.float32).reshape(-1, 3) if msg.width else np.zeros((0, 3))
        inside = (pts[:, 0] > self.fx0) & (pts[:, 0] < self.fx1) & (np.abs(pts[:, 1]) < self.fhw) \
            & (pts[:, 2] > 0.05) & (pts[:, 2] < 1.5)
        self.front[topic] = (self.get_clock().now(), int(inside.sum()))

    def front_blocked(self, now):
        n = 0
        for t, count in self.front.values():
            if (now - t).nanoseconds * 1e-9 < self.timeout:
                n += count
        return n >= self.fmin

    def on_imu(self, msg):
        q = msg.orientation
        roll = math.atan2(2 * (q.w * q.x + q.y * q.z), 1 - 2 * (q.x * q.x + q.y * q.y))
        pitch = math.asin(max(-1.0, min(1.0, 2 * (q.w * q.y - q.z * q.x))))
        self.tilt = max(abs(roll), abs(pitch))

    def on_cmd(self, msg):
        now = self.get_clock().now()
        age = None if self.last_perception is None else (now - self.last_perception).nanoseconds * 1e-9
        if age is None or age > max(self.stale_stop, self.timeout):
            state = 'STOP_STALE_PERCEPTION'
        elif age > self.timeout:
            state = 'SLOW_STALE_PERCEPTION'
        elif self.tilt > self.max_tilt:
            state = 'STOP_TILT'
        elif self.fwd_stop and msg.linear.x > 0.0 and self.front_blocked(now):
            state = 'BLOCK_FORWARD'
        else:
            state = 'GO'
        moving = abs(msg.linear.x) + abs(msg.linear.y) + abs(msg.angular.z) > 1e-3
        if state.startswith('STOP') and moving:
            self.get_logger().warn(f'{state}: blocking motion command', throttle_duration_sec=1.0)
            msg = Twist()
        elif state == 'SLOW_STALE_PERCEPTION':
            self.get_logger().info(f'perception stale {age:.1f} s: slow motion only', throttle_duration_sec=1.0)
            msg.linear.x = max(-self.stale_v, min(self.stale_v, msg.linear.x))
            msg.angular.z = max(-self.stale_w, min(self.stale_w, msg.angular.z))
        elif state == 'BLOCK_FORWARD':
            self.get_logger().info('obstacle ahead: forward blocked, turning/reversing allowed',
                                   throttle_duration_sec=2.0)
            msg.linear.x = 0.0
        if state != self.state:
            self.state = state
            self.state_pub.publish(String(data=state))
        self.pub.publish(msg)


def main():
    rclpy.init()
    node = SafetyGate()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
