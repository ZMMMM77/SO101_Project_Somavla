"""Configure and run two SO-101 arms on one Feetech bus."""

import argparse
import math
from dataclasses import replace
from pathlib import Path
import time

import numpy as np
from lerobot.motors.feetech import FeetechMotorsBus
from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
from lerobot.teleoperators.so_leader import SO101Leader, SO101LeaderConfig
from scservo_sdk import GroupSyncRead


CALIBRATION_DIR = Path(__file__).resolve().parent / "config"
LEADER_NAME = "my_leader_shared"
FOLLOWER_IDS = frozenset(range(1, 7))
LEADER_IDS = frozenset(range(7, 13))


def make_leader(port):
    leader = SO101Leader(SO101LeaderConfig(
        port=port, id=LEADER_NAME, calibration_dir=CALIBRATION_DIR, use_degrees=True
    ))
    motors = {name: replace(motor, id=motor.id + 6) for name, motor in leader.bus.motors.items()}
    leader.bus = FeetechMotorsBus(port, motors, leader.calibration)
    return leader


def check_ids(bus, expected):
    found = bus.broadcast_ping()
    if not found or set(found) != expected:
        raise ConnectionError(f"Expected IDs {sorted(expected)}; received {sorted(found or {})}.")
    return found


def validate_calibration(arm):
    calibration = arm.calibration
    motors = arm.bus.motors
    if set(calibration) != set(motors) or any(
        calibration[name].id != motor.id
        or not 0 <= calibration[name].range_min < calibration[name].range_max <= 4095
        for name, motor in motors.items()
    ):
        raise ValueError(f"Missing or invalid calibration: {arm.calibration_fpath}")
    if not arm.bus.is_calibrated:
        raise ValueError(f"Servo calibration does not match {arm.calibration_fpath}")


def positions_outside_calibration(arm, raw):
    return [
        f"ID {cal.id} {name}={raw[name]} outside [{cal.range_min}, {cal.range_max}]"
        for name, cal in arm.calibration.items()
        if not cal.range_min <= raw[name] <= cal.range_max
    ]


class SharedBusFollower:
    """Read the leader and mirror its calibrated joints through the same serial connection."""

    def __init__(self, port, robot_id, calibration_dir, execute, hz):
        import so101_cartesian_control as cart

        self.cart = cart
        self.execute = execute
        self.period = 1.0 / hz
        self.follower = SO101Follower(SO101FollowerConfig(
            port=port, id=robot_id, calibration_dir=calibration_dir, use_degrees=True
        ))
        self.leader = make_leader(port)
        self.bus = self.follower.bus
        self.kin = cart.SO101Kinematics(
            cart.DEFAULT_URDF, self.follower.calibration_fpath, joint_margin_deg=3.0
        )
        self.active = False
        self.torque_requested = False
        self.last_update = None

    def connect(self):
        self.bus.connect(handshake=False)
        check_ids(self.bus, FOLLOWER_IDS | LEADER_IDS)
        # Only the follower opens the serial port. The leader uses it for reads.
        leader_bus = self.leader.bus
        leader_bus.port_handler = self.bus.port_handler
        leader_bus.sync_reader = GroupSyncRead(self.bus.port_handler, leader_bus.packet_handler, 0, 0)
        validate_calibration(self.follower)
        validate_calibration(self.leader)
        for arm in (self.follower, self.leader):
            if any(arm.bus.sync_read("Torque_Enable", normalize=False).values()):
                raise ValueError("Start with torque off on both arms.")

    def feedback(self):
        observed = self.follower.get_observation()
        requested = self.leader.get_action()
        for values in (observed, requested):
            if not all(math.isfinite(values[key])
                       for key in (*self.cart.ARM_OBSERVATION_KEYS, self.cart.GRIPPER_KEY)):
                raise ValueError("Nonfinite arm feedback.")
        return observed, requested

    def joint_angles(self, positions):
        return self.cart.lerobot_deg_to_model_rad(
            [positions[key] for key in self.cart.ARM_OBSERVATION_KEYS]
        )

    def pose_errors(self, observed, requested):
        raw = self.bus.sync_read("Present_Position", normalize=False)
        leader_raw = self.leader.bus.sync_read("Present_Position", normalize=False)
        errors = positions_outside_calibration(self.follower, raw)
        errors.extend(positions_outside_calibration(self.leader, leader_raw))
        delta = np.rad2deg(np.abs(self.joint_angles(requested) - self.joint_angles(observed)))
        errors.extend(
            f"{joint} differs by {degrees:.1f} deg (startup limit 10 deg)"
            for joint, degrees in zip(self.cart.ARM_JOINTS, delta, strict=True)
            if degrees > 10.0
        )
        grip = self.cart.GRIPPER_KEY
        if abs(requested[grip] - observed[grip]) > 15.0:
            errors.append("Gripper openings differ by over 15 percentage points.")
        return errors

    def arm(self):
        raw = self.bus.sync_read("Present_Position", normalize=False)
        observed, requested = self.feedback()
        errors = self.pose_errors(observed, requested)
        if errors:
            raise ValueError("Align the arms before enabling motion. " + " | ".join(errors))
        self.kin.check_workspace(self.kin.fk(self.joint_angles(observed)).xyz_m)
        if any(self.bus.sync_read("Operating_Mode", normalize=False).values()):
            raise ValueError("All follower servos must be in position mode.")
        # Preload the measured position before enabling torque to replace stale goals.
        errors = positions_outside_calibration(self.follower, raw)
        if errors:
            raise ValueError("Hold the follower still before enabling motion. " + " | ".join(errors))
        self.bus.sync_write("Goal_Position", raw, normalize=False)
        if self.bus.sync_read("Goal_Position", normalize=False) != raw:
            raise ConnectionError("Could not verify the follower hold position.")
        latest_raw = self.bus.sync_read("Present_Position", normalize=False)
        if any(abs(latest_raw[name] - raw[name]) > 12 for name in raw):
            raise ValueError("Follower moved during startup. Restart with both arms supported.")
        self.torque_requested = True
        self.bus.enable_torque()
        self.active = True
        self.last_update = time.monotonic()

    def step(self):
        observed, requested = self.feedback()
        if not self.execute:
            return observed, None
        now = time.monotonic()
        dt = min(now - self.last_update, self.period)
        measured_q = self.joint_angles(observed)
        goal_q = np.clip(self.joint_angles(requested), self.kin.lower, self.kin.upper)
        step_limit = math.radians(12.0) * dt
        target_q = measured_q + np.clip(goal_q - measured_q, -step_limit, step_limit)
        self.kin.check_workspace(self.kin.fk(target_q).xyz_m)
        for arm in (self.follower, self.leader):
            raw = arm.bus.sync_read("Present_Position", normalize=False)
            errors = positions_outside_calibration(arm, raw)
            if errors:
                raise ValueError("Feedback left the calibrated range. " + " | ".join(errors))
        grip = self.cart.GRIPPER_KEY
        gripper_target = float(np.clip(requested[grip], 2.0, 98.0))
        next_grip = observed[grip] + float(np.clip(gripper_target - observed[grip], -15.0 * dt, 15.0 * dt))
        action = dict(zip(
            self.cart.ARM_OBSERVATION_KEYS, self.cart.model_rad_to_lerobot_deg(target_q), strict=True
        ))
        action[grip] = next_grip
        sent = self.follower.send_action(action)
        self.last_update = now
        return observed, sent

    def close(self):
        if self.bus.is_connected:
            try:
                if self.torque_requested:
                    self.bus.disable_torque(num_retry=3)
            finally:
                self.bus.disconnect(disable_torque=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", required=True)
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("check", help="Read IDs without writing to any servo")
    check.add_argument("arms", choices=("follower", "leader", "both"))
    set_id = commands.add_parser("set-id", help="Program one physically isolated leader servo at 1 Mbps")
    set_id.add_argument("joint", choices=range(1, 7), type=int, metavar="JOINT_1_TO_6")
    commands.add_parser("calibrate", help="Calibrate the leader with the follower disconnected")
    args = parser.parse_args()
    leader = make_leader(args.port)
    bus = leader.bus
    if args.command == "calibrate" and leader.calibration_fpath.exists():
        parser.error(f"Calibration already exists at {leader.calibration_fpath}. Back it up before recalibrating.")
    if args.command == "set-id":
        answer = input("Confirm exactly one leader servo is wired to the board. Type SINGLE to proceed: ")
        if answer.strip() != "SINGLE":
            parser.error("Servo ID was not changed.")

    try:
        bus.connect(handshake=False)
        bus.set_baudrate(bus.default_baudrate)
        if args.command == "check":
            expected = {"follower": FOLLOWER_IDS, "leader": LEADER_IDS, "both": FOLLOWER_IDS | LEADER_IDS}
            found = check_ids(bus, expected[args.arms])
            print(f"Detected servo IDs: {sorted(found)}")
            return
        if args.command == "calibrate":
            check_ids(bus, LEADER_IDS)
            leader.calibrate()
            return

        name = list(bus.motors)[args.joint - 1]
        motor = bus.motors[name]
        found = bus.broadcast_ping()
        if not found or len(found) != 1 or set(found.values()) != {bus.model_number_table[motor.model]}:
            raise ConnectionError(f"Expected a single STS3215 reply, got {found}. Check the wiring.")
        current_id = next(iter(found))
        if current_id != motor.id:
            bus.setup_motor(name, initial_baudrate=bus.default_baudrate, initial_id=current_id)
        check_ids(bus, {motor.id})
        print(f"Leader {name}: verified ID {motor.id}")
    finally:
        if bus.is_connected:
            bus.disconnect(disable_torque=False)


if __name__ == "__main__":
    main()
