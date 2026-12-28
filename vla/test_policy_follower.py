"""Policy execution on a simulated arm. No serial port or motor is used."""
import json
import math
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np
import rclpy
from std_msgs.msg import String

import so101_cartesian_control as cart
from vla import policy_follower
from vla.limits import fit_target

ROOT = Path(__file__).resolve().parents[1]
KEYS = (*cart.ARM_OBSERVATION_KEYS, cart.GRIPPER_KEY)
FOLDED = (-4.0, -108.2, 91.9, 89.4, -1.0, 5.0)


class SimulatedArm:
    """First-order joints with gravity sag on the elbow."""

    def __init__(self, pose=FOLDED, sag=3.7, lag=0.1):
        self.cart = cart
        self.kin = cart.SO101Kinematics(cart.DEFAULT_URDF, ROOT / "config/my_follower.json")
        self.pose = np.array(pose, dtype=float)
        self.goal = self.pose.copy()
        self.sag = np.array([0, 0, sag, 0, 0, 0])
        self.lag = lag
        self.blocked = False
        self.torque_requested = False
        self.sent = []
        self.bus = SimpleNamespace(sync_read=lambda *_args, **_kwargs: {})
        self.follower = SimpleNamespace(get_observation=self.observe, send_action=self.send)

    def observe(self):
        return dict(zip(KEYS, self.pose.tolist(), strict=True))

    def send(self, action):
        self.goal = np.array([action[key] for key in KEYS])
        self.sent.append(self.goal)

    def joint_angles(self, observed):
        return cart.lerobot_deg_to_model_rad([observed[key] for key in KEYS[:-1]])

    def enable_hold(self, *_args, **_kwargs):
        self.torque_requested = True

    def move(self, dt):
        if self.torque_requested and not self.blocked:
            self.pose += (self.goal - self.sag - self.pose) * min(1.0, dt / self.lag)


class PolicyFollowerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rclpy.init(domain_id=77)

    @classmethod
    def tearDownClass(cls):
        rclpy.shutdown()

    def setUp(self):
        self.clock = 1000.0
        self.enterContext(mock.patch.object(policy_follower, "positions_outside_calibration", return_value=[]))
        self.enterContext(mock.patch.object(policy_follower.time, "monotonic", lambda: self.clock))

    def start(self, speed=20.0, seconds=60, **arm):
        self.arm = SimulatedArm(**arm)
        self.node = policy_follower.PolicyFollower(self.arm, "s", True, speed, seconds)
        self.addCleanup(self.node.destroy_node)
        self.node.now = lambda: round(self.clock * 1e9)
        self.sequence = 0
        return self.node

    def run_for(self, seconds, target=None, cameras=True):
        for _ in range(round(seconds / policy_follower.PERIOD)):
            self.clock += policy_follower.PERIOD
            if cameras:
                self.node.cameras = dict.fromkeys(policy_follower.CAMERAS, self.node.now())
            if target is not None:
                self.sequence += 1
                self.node.receive(String(data=json.dumps({
                    "session": "s", "stamp_ns": self.node.now(), "sequence": self.sequence,
                    "positions": dict(zip(KEYS, target, strict=True)),
                })))
            self.node.tick()
            self.arm.move(policy_follower.PERIOD)

    def test_reaches_targets_at_the_calibrated_ends(self):
        node = self.start(speed=40)
        end = math.degrees(self.arm.kin.hard_upper[3])
        self.run_for(6, (0, 20, 10, end, -90, 25))
        self.assertFalse(node.finished)
        np.testing.assert_allclose(self.arm.goal, (0, 20, 10, end, -90, 25), atol=0.1)

    def test_speed_limit(self):
        self.start(speed=20)
        self.run_for(2, (0, 0, 0, 0, 0, 5))
        steps = np.abs(np.diff(self.arm.sent, axis=0))[:, :5].max()
        self.assertLessEqual(steps, 20 * policy_follower.PERIOD + 1e-6)

    def test_overshoot_is_clamped_and_nonsense_refused(self):
        kin = SimulatedArm().kin
        q, _grip, reason = fit_target(kin, (0, 20, 10, 92.0, 0, -3))
        self.assertIsNone(reason)
        self.assertAlmostEqual(q[3], kin.hard_upper[3])
        self.assertIn("wrist_flex", fit_target(kin, (0, 20, 10, 99.0, 0, 5))[2])
        self.assertIn("gripper", fit_target(kin, (0, 20, 10, 0, 0, 140))[2])
        self.assertIn("finite", fit_target(kin, (0, 20, math.nan, 0, 0, 5))[2])

    def test_lost_queue_or_camera_holds_with_torque_on(self):
        for lost in ({"target": None}, {"target": (0, 0, 0, 0, 0, 5), "cameras": False}):
            with self.subTest(lost=lost):
                node = self.start()
                self.run_for(1, (0, 0, 0, 0, 0, 5))
                self.assertFalse(node.finished)
                self.run_for(1, **lost)
                self.assertTrue(node.finished)
                self.assertTrue(self.arm.torque_requested)
                count = len(self.arm.sent)
                self.run_for(0.5, (0, 0, 0, 0, 0, 5))
                self.assertEqual(len(self.arm.sent), count)

    def test_blocked_arm_stops_within_one_second(self):
        node = self.start()
        self.run_for(1, (0, 0, 0, 0, 0, 5))
        self.arm.blocked = True
        self.run_for(1, (0, 0, 0, 0, 0, 5))
        self.assertTrue(node.finished)
        self.assertTrue(self.arm.torque_requested)

    def test_trial_time_ends_in_a_hold(self):
        node = self.start(seconds=2)
        self.run_for(3, (0, 0, 0, 0, 0, 5))
        self.assertTrue(node.finished)
        self.assertTrue(self.arm.torque_requested)


if __name__ == "__main__":
    unittest.main()
