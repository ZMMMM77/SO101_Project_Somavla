"""Consume a time-stamped SmolVLA queue on the shared bus without Xbox."""
import argparse
import json
import math
from pathlib import Path
import signal
import subprocess
import time

import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image, JointState
from std_msgs.msg import Float64, String
from rclpy.qos import qos_profile_sensor_data

from so101_shared_bus import SharedBusFollower, positions_outside_calibration
from .action_queue import MAX_AGE
from .interfaces import CAMERAS
from .limits import COUNT_RAD, fit_target

ROOT = Path(__file__).resolve().parents[1]
PORT = "/dev/serial/by-id/usb-1a86_USB_Single_Serial_5B3E088809-if00"
PERIOD = 0.05
MAX_AXIS_DEG_S = 20.0  # Demonstrations move at about 30 deg/s and peak above 100.
FASTEST_DEG_S = 60.0
MAX_GRIP_PP_S = 30.0
# The elbow sags up to 5 deg under gravity while still. In demonstrations slower than
# 25 deg/s, 99% of the joint errors stay below 9 deg.
TRACK_ERROR_DEG = 15.0
TRACK_ERROR_TICKS = 3
RUN_SECONDS = 90


def inward_step(current, target, lower, upper, max_step):
    target = np.clip(target, lower, upper)
    return current + np.clip(target-current, -max_step, max_step)


class PolicyFollower(Node):
    def __init__(self, arm, session, execute, speed=MAX_AXIS_DEG_S, seconds=RUN_SECONDS):
        super().__init__("so101_policy_follower", namespace="/so101")
        self.arm = arm
        self.execute = execute
        self.session = session
        self.speed = speed
        self.seconds = seconds
        self.off_track = 0
        self.cart = arm.cart
        self.kin = arm.kin
        self.keys = (*self.cart.ARM_OBSERVATION_KEYS, self.cart.GRIPPER_KEY)
        self.latest = None
        self.last_sample = (-1, -1)
        self.cameras = {}
        self.finished = False
        self.started = None
        self.last_step = None
        self.last_goal = None
        self.results = self.create_publisher(String, "policy_queue_result", 10)
        self.joint_pub = self.create_publisher(JointState, "joint_states", 10)
        self.grip_pub = self.create_publisher(Float64, "gripper_position", 10)
        self.create_subscription(String, "policy_queue", self.receive, 10)
        for topic in CAMERAS:
            self.create_subscription(
                Image, topic, lambda msg, name=topic: self.update_camera(name, msg),
                qos_profile_sensor_data,
            )
        self.create_timer(PERIOD, self.tick)

    def now(self):
        return self.get_clock().now().nanoseconds

    def update_camera(self, topic, msg):
        stamp = msg.header.stamp
        self.cameras[topic] = stamp.sec*10**9 + stamp.nanosec

    def reply(self, accepted, sequence, reason="", finished=False):
        self.results.publish(String(data=json.dumps(dict(
            session=self.session, sequence=sequence, accepted=accepted, finished=finished,
            motor_enabled=self.arm.torque_requested, reason=reason,
        ))))

    def receive(self, msg):
        seq = None
        try:
            packet = json.loads(msg.data)
            if not isinstance(packet, dict) or packet.get("session") != self.session:
                return
            stamp, seq = packet["stamp_ns"], packet["sequence"]
            if type(stamp) is not int or type(seq) is not int:
                raise ValueError("Invalid observation stamp or queue sequence")
            if seq <= self.last_sample[1] or stamp < self.last_sample[0]:
                raise ValueError("Out of order queue packet")
            if self.finished or not 0 <= self.now()-stamp <= MAX_AGE:
                raise ValueError("Stale packet or trial stopped")
            action = packet["positions"]
            if set(action) != set(self.keys):
                raise ValueError("Wrong joint keys")
            vals = np.asarray([action[name] for name in self.keys], dtype=float)
            q, opening, reason = fit_target(self.kin, vals)
            if reason:
                raise ValueError(reason)
            self.latest = (stamp, seq, q, opening)
            self.last_sample = (stamp, seq)
            if not self.execute:
                self.reply(True, seq, "dry-run target validated")
        except (TypeError, KeyError, ValueError, self.cart.CartesianControlError) as exc:
            self.reply(False, seq, str(exc))

    def publish_state(self, angles, gripper):
        j = JointState()
        j.header.stamp = self.get_clock().now().to_msg()
        j.name = list(self.cart.ARM_JOINTS)
        j.position = angles.tolist()
        self.joint_pub.publish(j)
        self.grip_pub.publish(Float64(data=float(gripper)))

    def hold_and_stop(self, reason):
        # Cease goal writes. Keep the last position command until local release/power-off.
        if self.finished:
            return
        self.latest = None
        self.finished = True
        self.reply(False, None, reason, finished=True)
        self.get_logger().warn(reason)
        if self.arm.torque_requested:
            self.get_logger().warn("机械臂保持在当前位置。先用手托住，再按 Ctrl+C 松力。")

    def tick(self):
        if self.finished:
            return
        try:
            raw = self.arm.bus.sync_read("Present_Position", normalize=False)
            violations = positions_outside_calibration(self.arm.follower, raw)
            if violations:
                raise ValueError(" | ".join(violations))
            observed = self.arm.follower.get_observation()
            current = self.arm.joint_angles(observed)
            grip = observed[self.cart.GRIPPER_KEY]
            self.publish_state(current, grip)
            if not self.execute:
                return
            now = self.now()
            ready = (
                self.latest is not None and 0 <= now-self.latest[0] <= MAX_AGE
                and len(self.cameras) == len(CAMERAS)
                and all(0 <= now-t <= 250_000_000 for t in self.cameras.values())
            )
            if not ready:
                if self.started is not None:
                    self.hold_and_stop("Live observation or queue expired. Holding last goal.")
                return
            if self.started is None:
                self.kin.check_workspace(self.kin.fk(current).xyz_m)
                self.arm.enable_hold(raw, raw, stability_ticks=3)
                self.last_goal = current
                self.last_gripper = grip
                self.started = self.last_step = time.monotonic()
                self.get_logger().info("Follower torque enabled at measured pose")
                return
            elapsed = time.monotonic()
            if elapsed-self.started >= self.seconds:
                self.hold_and_stop("Trial time reached. Holding last goal.")
                return
            dt = min(PERIOD, elapsed-self.last_step)
            stamp, seq, goal, opening = self.latest
            error = np.rad2deg(np.max(abs(self.last_goal-current)))
            self.off_track = self.off_track+1 if error > TRACK_ERROR_DEG else 0
            if self.off_track >= TRACK_ERROR_TICKS:
                raise RuntimeError(f"Follower is {error:.0f} deg away from its target. It may be blocked.")
            next_q = inward_step(self.last_goal,goal,self.kin.hard_lower,self.kin.hard_upper,
                                 math.radians(self.speed)*dt)
            next_grip = self.last_gripper + float(np.clip(
                opening-self.last_gripper, -MAX_GRIP_PP_S*dt, MAX_GRIP_PP_S*dt))
            if np.any(next_q < self.kin.hard_lower-COUNT_RAD) or np.any(next_q > self.kin.hard_upper+COUNT_RAD):
                raise ValueError("Command would leave the calibrated range")
            midpoint = (self.last_goal + next_q)/2
            for q in (midpoint,next_q):
                self.kin.check_workspace(self.kin.fk(q).xyz_m)
            command = dict(zip(self.keys, (*self.cart.model_rad_to_lerobot_deg(next_q), next_grip), strict=True))
            if self.now()-stamp > MAX_AGE:
                self.hold_and_stop("Policy target expired before motor write.")
                return
            self.arm.follower.send_action(command)
            self.last_goal, self.last_gripper, self.last_step = next_q,next_grip,elapsed
            if getattr(self, "last_ack", None) != seq:
                self.reply(True,seq)
                self.last_ack = seq
        except (OSError, RuntimeError, ValueError, self.cart.CartesianControlError) as exc:
            self.hold_and_stop(str(exc))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", required=True)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--speed", type=float, default=MAX_AXIS_DEG_S, help="Joint speed limit in deg/s")
    parser.add_argument("--seconds", type=float, default=RUN_SECONDS, help="Longest trial")
    args = parser.parse_args()
    if not 1 <= args.speed <= FASTEST_DEG_S or not 1 <= args.seconds <= 300:
        parser.error(f"Choose 1 to {FASTEST_DEG_S:.0f} deg/s and 1 to 300 seconds")
    if subprocess.run(["fuser", PORT],capture_output=True).returncode != 1:
        raise RuntimeError("Follower serial port is already owned or unavailable")
    rclpy.init()
    arm = SharedBusFollower(PORT,"my_follower",ROOT/"config",args.execute,1/PERIOD)
    node = None
    stopping = False
    hold = False
    def stop(_signal, _frame):
        nonlocal stopping
        stopping = True
    def pause(_signal, _frame):
        # Releasing torque drops the arm. The first request only stops the motion.
        nonlocal stopping, hold
        if arm.torque_requested and not (node is not None and node.finished):
            hold = True
        else:
            stopping = True
    def preview_ended(_signal, _frame):
        nonlocal stopping, hold
        if arm.torque_requested:
            hold = True
        else:
            stopping = True
    signal.signal(signal.SIGINT,pause)
    signal.signal(signal.SIGTERM,stop)
    signal.signal(signal.SIGUSR1,preview_ended)
    try:
        arm.connect()
        node = PolicyFollower(arm,args.session,args.execute,args.speed,args.seconds)
        node.get_logger().info("Waiting for live queue" if args.execute else "Torque-off queue validation")
        while rclpy.ok() and not stopping:
            if hold:
                hold = False
                node.hold_and_stop("Motion stopped.")
            rclpy.spin_once(node,timeout_sec=.1)
    finally:
        try:
            arm.close()
            if arm.torque_requested:
                print("Follower torque off verified",flush=True)
        finally:
            if node is not None:
                node.destroy_node()
            rclpy.try_shutdown()


if __name__ == "__main__":
    main()

