#!/usr/bin/env python3
"""
lifecycle_guard (2026-12-09): makes sure the Nav2 lifecycle nodes really become ACTIVE.

Why: on 2026-12-09 04:16 Nav2's lifecycle_manager sent "configure" to velocity_smoother, the node
configured, but its reply was lost ("failed to send response to /velocity_smoother/change_state
(timeout)" - a DDS hiccup while perception loads TensorRT). lifecycle_manager waits for that reply
forever, so planner_server was never activated: no global path (A*) in RViz, and the inactive
velocity_smoother would have passed no drive command at all. It happened once in ~30 launches.

What it does: after `start_delay` s (lifecycle_manager's turn first), every `period` s it asks
each node for its state and moves it on: unconfigured -> configure, inactive -> activate. Logs
once when everything is active, keeps checking quietly afterwards.
"""
import time

import rclpy
from lifecycle_msgs.msg import State, Transition
from lifecycle_msgs.srv import ChangeState, GetState
from rclpy.node import Node


class Guard(Node):
    def __init__(self):
        super().__init__('lifecycle_guard')
        self.declare_parameter('node_names', ['planner_server', 'velocity_smoother'])
        self.declare_parameter('start_delay', 25.0)
        self.declare_parameter('period', 5.0)
        self.names = list(self.get_parameter('node_names').value)
        self.t0 = time.time()
        self.delay = self.get_parameter('start_delay').value
        self.get_cli = {n: self.create_client(GetState, f'/{n}/get_state') for n in self.names}
        self.set_cli = {n: self.create_client(ChangeState, f'/{n}/change_state') for n in self.names}
        self.state = {n: None for n in self.names}
        self.busy = set()
        self.all_ok = False
        self.fixed = 0
        self.create_timer(self.get_parameter('period').value, self.check)

    def check(self):
        if time.time() - self.t0 < self.delay:
            return
        for n in self.names:
            if n in self.busy or not self.get_cli[n].service_is_ready():
                continue
            self.busy.add(n)
            fut = self.get_cli[n].call_async(GetState.Request())
            fut.add_done_callback(lambda f, n=n: self.on_state(n, f))
        ok = all(s == State.PRIMARY_STATE_ACTIVE for s in self.state.values())
        if ok and not self.all_ok:
            self.get_logger().info(f'Nav2 nodes active: {", ".join(self.names)}'
                                   + (f' ({self.fixed} transition(s) done by the guard)' if self.fixed else ''))
        elif not ok and time.time() - self.t0 > self.delay + 30 and int(time.time() - self.t0) % 30 < 5:
            self.get_logger().error('Nav2 not active: ' + ', '.join(f'{n}={self.state[n]}' for n in self.names)
                                    + ' - no global path / no drive commands until this is fixed')
        self.all_ok = ok

    def on_state(self, n, fut):
        self.busy.discard(n)
        try:
            st = fut.result().current_state.id
        except Exception:  # noqa: BLE001
            return
        self.state[n] = st
        tr = {State.PRIMARY_STATE_UNCONFIGURED: (Transition.TRANSITION_CONFIGURE, 'configure'),
              State.PRIMARY_STATE_INACTIVE: (Transition.TRANSITION_ACTIVATE, 'activate')}.get(st)
        if tr is None or not self.set_cli[n].service_is_ready():
            return
        self.get_logger().warn(f'{n} is {"unconfigured" if st == 1 else "inactive"} '
                               f'{time.time() - self.t0:.0f} s after start (Nav2 bringup stuck?): {tr[1]}')
        req = ChangeState.Request()
        req.transition.id = tr[0]
        self.busy.add(n)
        self.set_cli[n].call_async(req).add_done_callback(lambda f, n=n, what=tr[1]: self.on_changed(n, what, f))

    def on_changed(self, n, what, fut):
        self.busy.discard(n)
        try:
            ok = fut.result().success
        except Exception:  # noqa: BLE001
            ok = False
        if ok:
            self.fixed += 1
        self.get_logger().info(f'{n}: {what} {"done" if ok else "failed (will retry)"}')


def main():
    rclpy.init()
    node = Guard()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
