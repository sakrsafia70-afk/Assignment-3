#!/usr/bin/env python3
import math
import time
import threading

import rclpy
from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from builtin_interfaces.msg import Duration
from sensor_msgs.msg import JointState
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

from pick_place_arm.action import PickAndPlace

Z0 = 0.071 + 0.10
L2 = 0.128
L3 = 0.07
L4 = 0.11


def forward_kinematics(q1, q2, q3, q4):
    t2, t3, t4 = q2, q2 + q3, q2 + q3 + q4
    r = L2 * math.cos(t2) + L3 * math.cos(t3) + L4 * math.cos(t4)
    z = Z0 + L2 * math.sin(t2) + L3 * math.sin(t3) + L4 * math.sin(t4)
    return r * math.cos(q1), r * math.sin(q1), z


def _ik_for_pitch(x, y, z, phi, elbow_up=True):
    r = math.hypot(x, y)
    rw = r - L4 * math.cos(phi)
    zw = z - Z0 - L4 * math.sin(phi)
    d = (rw * rw + zw * zw - L2 * L2 - L3 * L3) / (2.0 * L2 * L3)
    if abs(d) > 1.0:
        return None
    q3 = -math.acos(d) if elbow_up else math.acos(d)
    q2 = math.atan2(zw, rw) - math.atan2(L3 * math.sin(q3), L2 + L3 * math.cos(q3))
    q4 = phi - q2 - q3
    q1 = math.atan2(y, x)
    return q1, q2, q3, q4


def inverse_kinematics(x, y, z, pitch_deg=-90.0, elbow_up=True):
    pref = math.radians(pitch_deg)
    candidates = [pref] + [math.radians(p) for p in range(-90, 91, 5)]
    for phi in candidates:
        for eu in (elbow_up, not elbow_up):
            sol = _ik_for_pitch(x, y, z, phi, eu)
            if sol is not None:
                return sol
    return None


class PickAndPlaceServer(Node):
    def __init__(self):
        super().__init__('pick_and_place_server')
        cb = ReentrantCallbackGroup()

        self.declare_parameter('joint_names', ['joint1', 'joint2', 'joint3', 'joint4'])
        self.declare_parameter('gripper_joint', 'gripper_joint')
        self.declare_parameter('joint_signs', [1.0, 1.0, 1.0, 1.0])
        self.declare_parameter('joint_offsets', [0.0, 0.0, 0.0, 0.0])
        self.declare_parameter('gripper_open', 0.0)
        self.declare_parameter('gripper_closed', 1.0)
        self.declare_parameter('tool_pitch_deg', -90.0)
        self.declare_parameter('tolerance_mm', 10.0)
        self.declare_parameter('move_time_s', 3.0)
        self.declare_parameter('move_timeout_s', 15.0)
        self.declare_parameter('gripper_wait_s', 1.5)
        self.declare_parameter('use_gripper', True)

        self.joint_names = list(self.get_parameter('joint_names').value)
        self.gripper_joint = self.get_parameter('gripper_joint').value
        self.signs = list(self.get_parameter('joint_signs').value)
        self.offsets = list(self.get_parameter('joint_offsets').value)

        self.js = {}
        self.js_lock = threading.Lock()
        self.create_subscription(JointState, '/joint_states', self._js_cb, 10,
                                 callback_group=cb)
        self.traj_pub = self.create_publisher(
            JointTrajectory, '/arm_controller/joint_trajectory', 10)

        self.gripper_cmd = self.get_parameter('gripper_open').value
        self.last_arm_cmd = None

        self._server = ActionServer(
            self, PickAndPlace, 'pick_and_place',
            execute_callback=self.execute,
            goal_callback=lambda g: GoalResponse.ACCEPT,
            cancel_callback=lambda g: CancelResponse.ACCEPT,
            callback_group=cb)
        self.get_logger().info('PickAndPlace action server ready on /pick_and_place')

    def _js_cb(self, msg):
        with self.js_lock:
            for n, p in zip(msg.name, msg.position):
                self.js[n] = p

    def current_ee(self):
        with self.js_lock:
            if not all(n in self.js for n in self.joint_names):
                return None
            raw = [self.js[n] for n in self.joint_names]
        q = [s * (r - o) for r, s, o in zip(raw, self.signs, self.offsets)]
        return forward_kinematics(*q)

    def send_trajectory(self, q_model, gripper):
        cmd = [s * q + o for q, s, o in zip(q_model, self.signs, self.offsets)]
        use_g = self.get_parameter('use_gripper').value
        msg = JointTrajectory()
        msg.joint_names = self.joint_names + ([self.gripper_joint] if use_g else [])
        pt = JointTrajectoryPoint()
        pt.positions = [float(c) for c in cmd] + ([float(gripper)] if use_g else [])
        t = float(self.get_parameter('move_time_s').value)
        pt.time_from_start = Duration(sec=int(t), nanosec=int((t % 1) * 1e9))
        msg.points = [pt]
        self.traj_pub.publish(msg)
        self.last_arm_cmd = q_model
        self.gripper_cmd = gripper

    @staticmethod
    def dist_mm(a, b):
        return int(round(1000.0 * math.dist(a, b)))

    @staticmethod
    def pose_xyz(p):
        return (p.position.x, p.position.y, p.position.z)

    def execute(self, goal_handle):
        goal = goal_handle.request
        result = PickAndPlace.Result()
        fb = PickAndPlace.Feedback()
        pick = self.pose_xyz(goal.pick_pose)
        drop = self.pose_xyz(goal.drop_pose)
        pitch = self.get_parameter('tool_pitch_deg').value

        def fail(msg):
            self.get_logger().error(msg)
            goal_handle.abort()
            result.success = False
            return result

        q_pick = inverse_kinematics(*pick, pitch_deg=pitch)
        q_drop = inverse_kinematics(*drop, pitch_deg=pitch)
        if q_pick is None:
            return fail(f'pick_pose {pick} is unreachable')
        if q_drop is None:
            return fail(f'drop_pose {drop} is unreachable')

        if self.current_ee() is None:
            t0 = time.time()
            while self.current_ee() is None and time.time() - t0 < 5.0:
                time.sleep(0.1)
            if self.current_ee() is None:
                return fail('No /joint_states received')

        g_open = self.get_parameter('gripper_open').value
        g_closed = self.get_parameter('gripper_closed').value
        wait_g = self.get_parameter('gripper_wait_s').value

        def move_phase(status, q, target):
            self.send_trajectory(q, self.gripper_cmd)
            tol = self.get_parameter('tolerance_mm').value
            timeout = self.get_parameter('move_timeout_s').value
            t0 = time.time()
            while rclpy.ok():
                if goal_handle.is_cancel_requested:
                    return 'cancel'
                ee = self.current_ee()
                d = self.dist_mm(ee, target)
                fb.status, fb.distance = status, d
                goal_handle.publish_feedback(fb)
                if d <= tol:
                    return 'ok'
                if time.time() - t0 > timeout:
                    return 'timeout'
                time.sleep(0.1)
            return 'cancel'

        def gripper_phase(status, value):
            self.send_trajectory(self.last_arm_cmd, value)
            fb.status, fb.distance = status, 0
            goal_handle.publish_feedback(fb)
            t0 = time.time()
            while time.time() - t0 < wait_g:
                if goal_handle.is_cancel_requested:
                    return 'cancel'
                goal_handle.publish_feedback(fb)
                time.sleep(0.1)
            return 'ok'

        steps = [
            lambda: move_phase(0, q_pick, pick),
            lambda: gripper_phase(1, g_closed),
            lambda: move_phase(2, q_drop, drop),
            lambda: gripper_phase(3, g_open),
        ]
        for i, step in enumerate(steps):
            r = step()
            if r == 'cancel':
                goal_handle.canceled()
                result.success = False
                return result
            if r == 'timeout':
                return fail(f'Timeout in phase {i}')

        goal_handle.succeed()
        result.success = True
        self.get_logger().info('Pick-and-place finished')
        return result


def main():
    rclpy.init()
    node = PickAndPlaceServer()
    ex = MultiThreadedExecutor()
    ex.add_node(node)
    try:
        ex.spin()
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
