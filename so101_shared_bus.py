"""Configure and run two SO-101 arms on one Feetech bus."""

import argparse
import json
import math
import os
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


def positions_outside_calibration(arm, raw, passive_motors=(), gripper_tolerance=0):
    errors = []
    for name, cal in arm.calibration.items():
        if name in passive_motors:
            continue
        lower, upper = cal.range_min, cal.range_max
        slack = gripper_tolerance if name == "gripper" else 0
        if not lower - slack <= raw[name] <= upper + slack:
            errors.append(f"ID {cal.id} {name}={raw[name]} outside [{lower}, {upper}]")
    return errors


class SharedBusFollower:
    """Read the leader and mirror its calibrated joints through the same serial connection."""

    driven_motor = None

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
            cart.DEFAULT_URDF, self.follower.calibration_fpath
        )
        self.active = False
        self.torque_requested = False
        self.torque_selection = self.driven_motor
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

    def range_errors(self, passive_motors=(), leader_gripper_tolerance=0):
        raw = self.bus.sync_read("Present_Position", normalize=False)
        leader_raw = self.leader.bus.sync_read("Present_Position", normalize=False)
        errors = positions_outside_calibration(self.follower, raw, passive_motors)
        errors.extend(positions_outside_calibration(
            self.leader, leader_raw, gripper_tolerance=leader_gripper_tolerance
        ))
        return errors

    def relative_targets(self, follower_start, leader_start, leader_current, reverse_keys=()):
        return {
            key: follower_start[key] + (leader_current[key] - leader_start[key])
            * (-1.0 if key in reverse_keys else 1.0)
            for key in (*self.cart.ARM_OBSERVATION_KEYS, self.cart.GRIPPER_KEY)
        }

    def pose_errors(self, observed, requested):
        errors = self.range_errors()
        for joint, key in zip(self.cart.ARM_JOINTS, self.cart.ARM_OBSERVATION_KEYS, strict=True):
            leader_deg, follower_deg = requested[key], observed[key]
            delta = abs(leader_deg - follower_deg)
            if delta > 10.0:
                errors.append(
                    f"{joint}: leader {leader_deg:+.1f} deg, follower {follower_deg:+.1f} deg, "
                    f"difference {delta:.1f} deg (limit 10 deg)"
                )
        grip = self.cart.GRIPPER_KEY
        leader_grip, follower_grip = requested[grip], observed[grip]
        delta = abs(leader_grip - follower_grip)
        if delta > 15.0:
            errors.append(
                f"gripper: leader {leader_grip:.1f}%, follower {follower_grip:.1f}%, "
                f"difference {delta:.1f} percentage points (limit 15)"
            )
        return errors

    def arm(self):
        raw = self.bus.sync_read("Present_Position", normalize=False)
        observed, requested = self.feedback()
        errors = self.pose_errors(observed, requested)
        if errors:
            raise ValueError("Align the arms before enabling motion. " + " | ".join(errors))
        self.kin.check_workspace(self.kin.fk(self.joint_angles(observed)).xyz_m)
        errors = positions_outside_calibration(self.follower, raw)
        if errors:
            raise ValueError("Hold the follower still before enabling motion. " + " | ".join(errors))
        self.enable_hold(raw, raw)
        self.active = True
        self.last_update = time.monotonic()

    def enable_hold(self, measured_raw, goal_raw, stability_ticks=12):
        active = list(goal_raw)
        modes = self.bus.sync_read("Operating_Mode", active, normalize=False, num_retry=2)
        if any(modes.get(name) != 0 for name in active):
            raise ValueError("All active follower servos must be in position mode.")
        latest_raw = self.bus.sync_read("Present_Position", normalize=False, num_retry=2)
        if any(abs(latest_raw[name] - measured_raw[name]) > stability_ticks for name in measured_raw):
            raise ValueError("Follower moved during startup. Restart with both arms supported.")
        # STS3215 can enable torque on a Goal_Position write, even if readback fails.
        prior = self.torque_selection if self.torque_requested else ()
        self.torque_selection = list(dict.fromkeys((*prior, *active)))
        self.torque_requested = True
        self.bus.sync_write("Goal_Position", goal_raw, normalize=False)
        for name, value in goal_raw.items():
            if self.bus.read("Goal_Position", name, normalize=False, num_retry=2) != value:
                raise ConnectionError(f"Could not verify the follower hold position for {name}.")
        self.bus.enable_torque(active, num_retry=2)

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
                    selection = self.torque_selection
                    if isinstance(selection, str):
                        motors = [selection]
                    else:
                        motors = selection or list(self.follower.calibration)
                    failures = []
                    for motor in motors:
                        try:
                            self.bus.disable_torque(motor, num_retry=2)
                        except (OSError, RuntimeError) as error:
                            failures.append(f"{motor}: {error}")
                    try:
                        status = self.bus.sync_read("Torque_Enable", motors, normalize=False, num_retry=2)
                    except (OSError, RuntimeError) as error:
                        failures.append(f"Could not verify torque state: {error}")
                    else:
                        still_enabled = [name for name in motors if status.get(name) != 0]
                        if still_enabled:
                            failures.append(f"Torque off not verified for: {', '.join(still_enabled)}")
                    if failures:
                        raise ConnectionError(" | ".join(failures))
            finally:
                self.bus.disconnect(disable_torque=False)


class SharedBusBaseFollower(SharedBusFollower):
    """Verify relative following on the base while the arm rests on its support."""

    driven_motor = "shoulder_pan"
    base_key = "shoulder_pan.pos"
    travel_deg = 5.0
    rate_deg_per_s = 5.0

    def check_base_range(self, arm):
        motor = self.driven_motor
        raw = arm.bus.read("Present_Position", motor, normalize=False)
        cal = arm.calibration[motor]
        if not cal.range_min <= raw <= cal.range_max:
            raise ValueError(
                f"Base servo ID {cal.id} position {raw} is outside "
                f"[{cal.range_min}, {cal.range_max}]."
            )
        return raw

    def arm(self):
        motor = self.driven_motor
        raw = self.check_base_range(self.follower)
        self.check_base_range(self.leader)
        observed, requested = self.feedback()
        self.follower_start = observed
        self.leader_start = requested
        self.base_target = observed[self.base_key]
        lower = self.cart.model_rad_to_lerobot_deg(self.kin.lower)[0]
        upper = self.cart.model_rad_to_lerobot_deg(self.kin.upper)[0]
        if not lower <= self.base_target <= upper:
            raise ValueError("Follower base is outside its startup limits.")
        self.base_lower = max(lower, self.base_target - self.travel_deg)
        self.base_upper = min(upper, self.base_target + self.travel_deg)
        self.kin.check_workspace(self.kin.fk(self.joint_angles(observed)).xyz_m)
        if self.bus.read("Operating_Mode", motor, normalize=False, num_retry=2) != 0:
            raise ValueError("The follower base servo must be in position mode.")
        if abs(self.check_base_range(self.follower) - raw) > 4:
            raise ValueError("Follower base moved during startup. Restart with both arms steady.")
        self.torque_requested = True
        self.bus.write("Goal_Position", motor, raw, normalize=False)
        if self.bus.read("Goal_Position", motor, normalize=False, num_retry=2) != raw:
            raise ConnectionError("Could not verify the base hold position.")
        self.bus.enable_torque(motor, num_retry=2)
        self.active = True
        self.last_update = time.monotonic()

    def step(self):
        observed, requested = self.feedback()
        self.check_base_range(self.follower)
        self.check_base_range(self.leader)
        goal = self.relative_targets(self.follower_start, self.leader_start, requested)[self.base_key]
        goal = float(np.clip(goal, self.base_lower, self.base_upper))
        now = time.monotonic()
        limit = self.rate_deg_per_s * min(now - self.last_update, self.period)
        target = self.base_target + float(np.clip(goal - self.base_target, -limit, limit))
        self.last_update = now
        self.kin.check_workspace(self.kin.fk(
            self.joint_angles({**observed, self.base_key: target})
        ).xyz_m)
        if target != self.base_target:
            self.bus.write("Goal_Position", self.driven_motor, target)
            self.base_target = target
        # The base test reports measured positions without publishing a full-arm command.
        return observed, None


class SharedBusRelativeFollower(SharedBusFollower):
    """Mirror joint changes from the measured startup poses of both arms."""

    wrist_motor = "wrist_flex"
    wrist_key = "wrist_flex.pos"
    roll_key = "wrist_roll.pos"
    # The leader trigger can cross the recorded endpoint by a few encoder counts.
    # LeRobot clips its normalized input to 0–100% before it reaches the mapping.
    leader_gripper_tolerance = 4

    def __init__(self, port, robot_id, calibration_dir, execute, hz, recover_wrist, reverse_joints,
                 fixed_start=False, passive_wrist=False, test_joint="", trace=False, defer_wrist=False):
        super().__init__(port, robot_id, calibration_dir, execute, hz)
        self.recover_wrist = recover_wrist
        if passive_wrist and recover_wrist:
            raise ValueError("Select either passive wrist or wrist recovery.")
        self.passive_motors = (self.wrist_motor,) if passive_wrist else ()
        self.defer_wrist = defer_wrist and not (passive_wrist or recover_wrist or test_joint)
        self.waiting_for_wrist = False
        self.wrist_stability = []
        if test_joint and test_joint not in ("shoulder_lift", "elbow_flex", "wrist_flex"):
            raise ValueError("relative_test_joint must be shoulder_lift, elbow_flex or wrist_flex")
        if test_joint and fixed_start:
            raise ValueError("Single-joint tests require relative_fixed_start=false")
        if test_joint and test_joint in self.passive_motors:
            raise ValueError("A wrist flex test requires relative_passive_wrist=false")
        self.test_joint = test_joint
        self.test_key = f"{test_joint}.pos" if test_joint else None
        self.report_axes = (test_joint,) if test_joint else ("shoulder_lift", "elbow_flex") if trace else ()
        self.report_samples = {}
        self.position_limits = {self.cart.GRIPPER_KEY: (0.0, 100.0)}
        for name in self.cart.ARM_JOINTS:
            cal = self.follower.calibration[name]
            half_range_deg = (cal.range_max - cal.range_min) * 180.0 / 4095.0
            self.position_limits[f"{name}.pos"] = (-half_range_deg, half_range_deg)
        self.policy_capture = os.environ.get("SO101_POLICY_CAPTURE") == "1"
        if self.policy_capture:
            if fixed_start or passive_wrist or recover_wrist or test_joint:
                raise ValueError("Policy capture needs the measured start and all joints active.")
            self.defer_wrist = False
            # Keep one encoder count for integer truncation and float32 serialization.
            pad = math.radians(360 / 4095)
            lo = self.cart.model_rad_to_lerobot_deg(self.kin.lower + pad)
            hi = self.cart.model_rad_to_lerobot_deg(self.kin.upper - pad)
            for key, a, b in zip(self.cart.ARM_OBSERVATION_KEYS, lo, hi, strict=True):
                self.position_limits[key] = (float(min(a,b)), float(max(a,b)))
        self.reverse_keys = {f"{name}.pos" for name in reverse_joints}
        allowed_keys = {*self.cart.ARM_OBSERVATION_KEYS, self.cart.GRIPPER_KEY}
        if not self.reverse_keys <= allowed_keys:
            raise ValueError(f"Unknown relative_reverse_joints entries: {sorted(self.reverse_keys - allowed_keys)}")
        self.saved_start = None
        if fixed_start:
            saved = json.loads((calibration_dir / "relative_start.json").read_text())
            self.saved_start = (saved["follower"], saved["leader"])
            if any(set(pose) != allowed_keys or not all(math.isfinite(v) for v in pose.values())
                   for pose in self.saved_start):
                raise ValueError("Invalid relative_start.json")

    def check_saved_start(self, observed, requested):
        if self.saved_start is None:
            return
        for arm, pose, saved in zip(("follower", "leader"), (observed, requested), self.saved_start, strict=True):
            for key, value in pose.items():
                limit = 10.0 if key == self.cart.GRIPPER_KEY else 5.0
                if abs(value - saved[key]) > limit:
                    raise ValueError(f"{arm} {key} is too far from the saved startup pose.")

    def wrist_health(self):
        readings = {}
        for register in ("Torque_Enable", "Status", "Present_Load", "Present_Current", "Present_Voltage"):
            try:
                readings[register] = self.bus.read(register, self.wrist_motor, normalize=False)
            except (OSError, RuntimeError):
                readings[register] = "unreadable"
        return readings

    def arm(self):
        raw = self.bus.sync_read("Present_Position", normalize=False)
        leader_raw = self.leader.bus.sync_read("Present_Position", normalize=False)
        goal_raw = raw.copy()
        wrist = self.wrist_motor
        cal = self.follower.calibration[wrist]
        wrist_raw = raw[wrist]
        wrist_limit = min(cal.range_max, max(cal.range_min, wrist_raw))
        if self.defer_wrist and wrist_raw != wrist_limit:
            self.passive_motors = (wrist,)
            self.waiting_for_wrist = True
        if self.recover_wrist and 0 < abs(wrist_raw - wrist_limit) <= 24:
            goal_raw[wrist] = wrist_limit + (12 if wrist_raw < wrist_limit else -12)

        errors = positions_outside_calibration(self.follower, goal_raw, self.passive_motors)
        errors.extend(positions_outside_calibration(
            self.leader, leader_raw, gripper_tolerance=self.leader_gripper_tolerance
        ))
        if errors:
            raise ValueError("Relative startup joint range check failed. " + " | ".join(errors))
        observed, requested = self.feedback()
        self.check_saved_start(observed, requested)
        if self.policy_capture:
            self.check_policy_capture(observed)
        if goal_raw[wrist] != wrist_raw:
            # Bring only the wrist into range before powering the other joints.
            recovery_target = goal_raw[wrist]
            self.enable_hold(raw, {wrist: recovery_target}, stability_ticks=4)
            started = time.monotonic()
            deadline = started + 1.5
            early_health = None
            wrist_now = wrist_raw
            in_range_count = 0
            while time.monotonic() < deadline:
                wrist_now = self.bus.read("Present_Position", wrist, normalize=False, num_retry=2)
                in_range_count = in_range_count + 1 if cal.range_min <= wrist_now <= cal.range_max else 0
                if in_range_count >= 3:
                    break
                if early_health is None and time.monotonic() - started >= 0.25:
                    early_health = self.wrist_health()
                time.sleep(0.02)
            else:
                raise ValueError(
                    f"Wrist did not return to its calibrated range: {wrist_raw} -> {wrist_now}, "
                    f"target {recovery_target}, range [{cal.range_min}, {cal.range_max}]. "
                    f"Powered wrist registers after 0.25s: {early_health}; at timeout: {self.wrist_health()}."
                )
            raw = self.bus.sync_read("Present_Position", normalize=False, num_retry=2)
        hold = {name: value for name, value in raw.items() if name not in self.passive_motors}
        errors = positions_outside_calibration(self.follower, raw, self.passive_motors)
        if errors:
            raise ValueError("Feedback changed during relative startup. " + " | ".join(errors))
        self.enable_hold(raw, hold, stability_ticks=4)
        observed, requested = self.feedback()
        self.check_saved_start(observed, requested)
        self.follower_start, self.leader_start = self.saved_start or (observed, requested)
        if self.test_key:
            lower, upper = self.position_limits[self.test_key]
            start = observed[self.test_key]
            self.position_limits[self.test_key] = (max(lower, start - 10.0), min(upper, start + 10.0))
        self.previous_roll = requested[self.roll_key]
        self.continuous_roll = self.previous_roll
        self.active = True

    def check_policy_capture(self, action):
        q = self.joint_angles(action)
        errors = self.kin.joint_limit_violations(q, tolerance_deg=0.0)
        if errors:
            raise ValueError("Policy capture: " + " | ".join(errors))
        self.kin.check_workspace(self.kin.fk(q).xyz_m)

    def try_engage_wrist(self, observed, requested):
        wrist = self.wrist_motor
        raw = self.bus.read("Present_Position", wrist, normalize=False, num_retry=1)
        cal = self.follower.calibration[wrist]
        if not cal.range_min <= raw <= cal.range_max:
            self.wrist_stability.clear()
            return
        self.wrist_stability.append(raw)
        self.wrist_stability = self.wrist_stability[-6:]
        if len(self.wrist_stability) < 6 or max(self.wrist_stability) - min(self.wrist_stability) > 3:
            return
        self.enable_hold({wrist: raw}, {wrist: raw}, stability_ticks=3)
        self.follower_start = {**self.follower_start, self.wrist_key: observed[self.wrist_key]}
        self.leader_start = {**self.leader_start, self.wrist_key: requested[self.wrist_key]}
        self.passive_motors = ()
        self.waiting_for_wrist = False

    def step(self):
        try:
            observed, requested = self.feedback()
        except ConnectionError:
            observed, requested = self.feedback()
        if self.waiting_for_wrist:
            self.try_engage_wrist(observed, requested)
        roll = requested[self.roll_key]
        self.continuous_roll += (roll - self.previous_roll + 180.0) % 360.0 - 180.0
        self.previous_roll = roll
        goal = self.relative_targets(
            self.follower_start, self.leader_start,
            {**requested, self.roll_key: self.continuous_roll}, self.reverse_keys,
        )
        action = {
            key: min(upper, max(lower, goal[key]))
            for key, (lower, upper) in self.position_limits.items()
            if key.removesuffix(".pos") not in self.passive_motors
            and (self.test_key is None or key == self.test_key)
        }
        if self.policy_capture:
            self.check_policy_capture(action)
        sent = self.follower.send_action(action)
        for name in self.report_axes:
            key = f"{name}.pos"
            self.report_samples[name] = (
                requested[key] - self.leader_start[key], goal[key], sent[key], observed[key]
            )
        return observed, None if self.test_key or self.passive_motors else sent

    def tracking_report(self):
        if not self.report_samples:
            return ""
        fields = (
            ("register", "Goal_Position", True), ("torque", "Torque_Enable", False),
            ("load", "Present_Load", False), ("current", "Present_Current", False),
            ("voltage", "Present_Voltage", False), ("status", "Status", False),
        )
        readback = {name: [] for name in self.report_axes}
        for label, register, normalize in fields:
            try:
                values = self.bus.sync_read(register, self.report_axes, normalize=normalize)
            except (OSError, RuntimeError):
                values = {}
            for name in self.report_axes:
                value = values.get(name)
                if value is None:
                    readback[name].append(f"{label}=unreadable")
                else:
                    readback[name].append(f"{label}={value:+.1f} deg" if normalize else f"{label}={value}")
        lines = []
        for name, (leader_delta, mapped, target, actual) in self.report_samples.items():
            lines.append(
                f"{name} | leader delta {leader_delta:+.1f} deg | mapped {mapped:+.1f} deg | "
                f"target {target:+.1f} deg | follower {actual:+.1f} deg | "
                + " ".join(readback[name])
            )
        return "\n".join(lines)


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
