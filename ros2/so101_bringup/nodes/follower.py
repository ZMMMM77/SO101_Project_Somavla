#!/usr/bin/env python3
"""Control the follower from either the shared servo bus or ROS Joy messages."""

import math
import os
import signal
import time

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Joy

from common import AXES, BUTTONS, JOY_QOS, ArmTopics, configure_project, init_ros
from policy_input import PolicyInput


class JoyInput:
    name = "ROS Xbox input"

    def __init__(self, args, xbox, controller, timeout):
        self.xbox = xbox
        self.neutral = controller.neutral
        self.mapper = xbox.XboxActionMapper(args.deadzone, args.trigger_threshold)
        self.timeout = timeout
        self.state = xbox.XboxState()
        self.received_at = None
        self.armed = False

    def receive(self, message):
        if len(message.axes) != len(AXES) or len(message.buttons) != len(BUTTONS):
            return
        if any(not math.isfinite(value) or abs(value) > 1.0 for value in message.axes):
            return
        if any(value not in (0, 1) for value in message.buttons):
            return
        values = dict(zip(AXES, message.axes, strict=True))
        values.update(zip(BUTTONS, map(bool, message.buttons), strict=True))
        if not (0.0 <= values["left_trigger"] <= 1.0 and 0.0 <= values["right_trigger"] <= 1.0):
            return
        now = time.monotonic()
        if self.received_at is not None and now - self.received_at > self.timeout:
            self.armed = False
        self.received_at = now
        state = self.xbox.XboxState(timestamp=now, **values)
        if not self.armed:
            self.armed = self.neutral(state) and not state.lb and not state.menu
        self.state = state if self.armed else self.xbox.XboxState()

    @property
    def ready(self):
        return (self.armed and self.received_at is not None
                and time.monotonic() - self.received_at <= self.timeout)

    def connect(self):
        if not self.ready:
            raise self.xbox.XboxInputError("Waiting for a fresh neutral ROS controller sample.")

    def update(self):
        if not self.ready:
            self.armed = False
            self.state = self.xbox.XboxState()
        return self.state

    def get_action(self, *, update=False):
        return self.mapper.map_action(self.update() if update else self.state)

    def get_teleop_events(self):
        return self.mapper.map_events(self.state)

    def disconnect(self):
        self.armed = False


class Follower(Node):
    def __init__(self):
        super().__init__("follower")
        root = configure_project(self.declare_parameter("project_dir", os.getcwd()).value)
        port = self.declare_parameter("port", "/dev/ttyACM0").value
        robot_id = self.declare_parameter("robot_id", "my_follower").value
        execute = self.declare_parameter("enable_motion", False).value
        timeout = self.declare_parameter("joy_timeout", 0.25).value
        policy_mode = self.declare_parameter("policy_mode", "off").value
        teleop_source = self.declare_parameter("teleop_source", "xbox").value
        max_shared_hz = 50.0 if teleop_source == "shared_bus_relative" else 30.0
        hz = self.declare_parameter("hz", 50.0 if teleop_source == "shared_bus_relative" else 20.0).value
        policy_timeout = self.declare_parameter("policy_timeout", 0.75).value
        sources = (
            "xbox", "shared_bus", "shared_bus_relative_preview",
            "shared_bus_relative_base", "shared_bus_relative",
        )
        if teleop_source not in sources:
            raise ValueError(f"teleop_source must be one of {', '.join(sources)}")
        self.topics = ArmTopics(self)
        self.shared = None
        self.steps = None
        self.finished = False
        if teleop_source != "xbox":
            from so101_shared_bus import SharedBusBaseFollower, SharedBusFollower, SharedBusRelativeFollower

            self.relative_preview = teleop_source == "shared_bus_relative_preview"
            base_test = teleop_source == "shared_bus_relative_base"
            self.relative_live = teleop_source == "shared_bus_relative"
            if self.relative_preview and execute:
                raise ValueError("Relative preview requires enable_motion=false")
            if (base_test or self.relative_live) and not execute:
                raise ValueError(f"{teleop_source} requires enable_motion=true")
            if policy_mode != "off":
                raise ValueError("Shared-bus leader control requires policy_mode=off")
            if not 1.0 <= hz <= max_shared_hz:
                raise ValueError(f"hz must be within [1, {max_shared_hz:g}]")
            if self.relative_live:
                recover_wrist = self.declare_parameter("relative_wrist_recovery", False).value
                fixed_start = self.declare_parameter("relative_fixed_start", False).value
                passive_wrist = self.declare_parameter("relative_passive_wrist", False).value
                defer_wrist = self.declare_parameter("relative_defer_wrist", False).value
                test_joint = self.declare_parameter("relative_test_joint", "").value
                trace = self.declare_parameter("relative_trace", False).value
                reversal = self.declare_parameter("relative_reverse_joints", "").value
                reverse_joints = [name.strip() for name in reversal.split(",") if name.strip()]
                self.shared = SharedBusRelativeFollower(
                    port, robot_id, root / "config", execute, hz, recover_wrist, reverse_joints,
                    fixed_start=fixed_start, passive_wrist=passive_wrist, test_joint=test_joint,
                    trace=trace, defer_wrist=defer_wrist,
                )
                self.next_tracking_report = 0.0
                self.last_tracking_report = None
            else:
                controller = SharedBusBaseFollower if base_test else SharedBusFollower
                self.shared = controller(port, robot_id, root / "config", execute, hz)
            self.next_alignment_report = 0.0
            self.last_alignment_errors = None
            if self.relative_preview:
                preview_joint = self.declare_parameter("preview_joint", "shoulder_pan").value
                cart = self.shared.cart
                keys = (*cart.ARM_OBSERVATION_KEYS, cart.GRIPPER_KEY)
                self.preview_keys = tuple(
                    key for key in keys if preview_joint in ("all", key.removesuffix(".pos"))
                )
                if not self.preview_keys:
                    names = ", ".join(key.removesuffix(".pos") for key in keys)
                    raise ValueError(f"preview_joint must be one of {names}, or all")
                self.relative_reference = None
                self.last_relative_report = None
                self.next_limit_report = 0.0
            self.shared_timer = self.create_timer(1.0 / hz, self.step_shared)
            return

        import xbox_official_control as controller
        import xbox_teleoperator as xbox

        if policy_mode not in ("off", "preview", "live"):
            raise ValueError("policy_mode must be off, preview or live")
        if (policy_mode == "preview" and execute) or (policy_mode == "live" and not execute):
            raise ValueError("Preview requires motion disabled; live requires enable_motion")
        if not 0.1 <= policy_timeout <= 2.0:
            raise ValueError("policy_timeout must be within [0.1, 2.0] seconds")
        if not 0.1 <= timeout <= 1.0:
            raise ValueError("joy_timeout must be within [0.1, 1.0] seconds")
        args = controller.build_parser().parse_args([
            "control", "--port", port, "--robot-id", robot_id,
            "--hz", str(hz), "--calibration", str(root / "config" / f"{robot_id}.json"),
            *(["--execute"] if execute else []),
        ])
        controller.validate(args)
        self.policy = None if policy_mode == "off" else PolicyInput(
            self, controller.cart_module(), args, policy_mode, policy_timeout
        )
        self.joy = JoyInput(args, xbox, controller, timeout)
        self.create_subscription(Joy, "joy", self.joy.receive, JOY_QOS)
        self.controller = controller
        self.args = args
        self.create_timer(1.0 / hz, self.step)
        if policy_mode == "preview":
            self.get_logger().info("Policy preview ready; serial connection disabled.")
        elif execute:
            if policy_mode == "live":
                self.get_logger().info("Hold RB with the sticks and triggers released to apply fresh policy targets.")
            self.get_logger().info("Release the Xbox sticks, triggers and RB to connect the arm.")
        else:
            self.get_logger().info("Motion disabled. Waiting for Xbox input only.")

    def step_shared(self):
        try:
            if not self.shared.bus.is_connected:
                self.shared.connect()
                if self.shared.execute:
                    if self.relative_live and self.shared.recover_wrist:
                        self.get_logger().info("Relative startup with optional wrist return to range.")
                    self.shared.arm()
                    if self.shared.driven_motor:
                        self.get_logger().info("Relative base follow enabled within 5 deg of startup.")
                    elif self.relative_live and self.shared.test_joint:
                        self.get_logger().info(
                            f"Relative joint test enabled: {self.shared.test_joint}. Other joints hold position."
                        )
                    elif self.relative_live and self.shared.waiting_for_wrist:
                        self.get_logger().info("Five axes following. Wrist flex will join when settled in range.")
                    elif self.relative_live and self.shared.passive_motors:
                        self.get_logger().info("Relative five-axis follow enabled. Direct targets; wrist flex is off.")
                    elif self.relative_live:
                        self.get_logger().info("Relative full-arm follow enabled. Direct joint targets.")
                    else:
                        self.get_logger().info("Leader following enabled. Support the follower before Ctrl+C.")
                else:
                    self.get_logger().info("Shared bus connected with torque off.")
            if self.relative_preview:
                observed, requested = self.shared.feedback()
                sent = None
                if time.monotonic() >= self.next_alignment_report:
                    self.report_relative_preview(observed, requested)
            else:
                wrist_waiting = self.relative_live and self.shared.waiting_for_wrist
                observed, sent = self.shared.step()
                if wrist_waiting and not self.shared.waiting_for_wrist:
                    self.get_logger().info("Wrist flex joined. All six axes following.")
                if self.relative_live and self.shared.report_axes and time.monotonic() >= self.next_tracking_report:
                    self.next_tracking_report = time.monotonic() + 0.25
                    report = self.shared.tracking_report()
                    if report and report != self.last_tracking_report:
                        self.last_tracking_report = report
                        self.get_logger().info(report)
                if not self.shared.execute and time.monotonic() >= self.next_alignment_report:
                    self.report_alignment()
        except (OSError, RuntimeError, ValueError, KeyError) as error:
            self.shared_timer.cancel()
            if self.shared.active:
                self.get_logger().error(
                    f"Following stopped at the last goal. Support the follower before Ctrl+C. {error}"
                )
            else:
                self.get_logger().error(f"Shared-bus startup stopped: {error}")
                self.finished = True
            return
        self.topics.position(observed)
        if sent is not None:
            self.topics.position(sent, command=True)

    def report_alignment(self):
        self.next_alignment_report = time.monotonic() + 2.0
        observed, requested = self.shared.feedback()
        errors = self.shared.pose_errors(observed, requested)
        if errors == self.last_alignment_errors:
            return
        self.last_alignment_errors = errors
        if errors:
            self.get_logger().warning("Joint alignment:\n  " + "\n  ".join(errors))
        else:
            self.get_logger().info("Alignment OK. Motion is disabled.")

    def report_relative_preview(self, observed, requested):
        now = time.monotonic()
        self.next_alignment_report = now + 0.2
        cart = self.shared.cart
        if self.relative_reference is None:
            self.relative_reference = (observed.copy(), requested.copy())
            self.get_logger().info("Relative baseline captured. Motion is disabled.")
        follower_start, leader_start = self.relative_reference
        target = self.shared.relative_targets(follower_start, leader_start, requested)
        report = "\n".join(
            f"{key.removesuffix('.pos')} | leader delta {requested[key] - leader_start[key]:+.1f} "
            f"{'pp' if key == cart.GRIPPER_KEY else 'deg'} | follower target {target[key]:+.1f} "
            f"{'%' if key == cart.GRIPPER_KEY else 'deg'}"
            for key in self.preview_keys
        )
        if report != self.last_relative_report:
            self.last_relative_report = report
            self.get_logger().info(report)
        if now < self.next_limit_report:
            return
        self.next_limit_report = now + 2.0
        errors = self.shared.range_errors()
        errors.extend(self.shared.kin.joint_limit_violations(
            self.shared.joint_angles(target), tolerance_deg=0.0
        ))
        if not 0.0 <= target[cart.GRIPPER_KEY] <= 100.0:
            errors.append("Relative gripper target is outside 0–100%.")
        if errors != self.last_alignment_errors:
            self.last_alignment_errors = errors
            if errors:
                self.get_logger().warning("Relative preview limits:\n  " + "\n  ".join(errors))
            else:
                self.get_logger().info("Relative preview joint limits passed. Motion is disabled.")

    def step(self):
        if not self.args.execute or self.finished:
            return
        if self.steps is None:
            if not self.joy.ready or not self.controller.neutral(self.joy.state):
                return
            self.steps = self.controller.control_steps(
                self.args, teleop_factory=lambda **_: self.joy,
                observation_callback=self.topics.position,
                action_callback=lambda values: self.topics.position(values, command=True),
                policy_target=self.policy.target if self.policy is not None else None,
            )
        try:
            next(self.steps)
        except StopIteration:
            self.finished = True

    def close(self):
        if self.shared is not None:
            try:
                self.shared.close()
            except (OSError, RuntimeError) as error:
                self.get_logger().error(f"Torque release failed. Support the follower and cut motor power. {error}")
                raise
            if self.shared.torque_requested:
                self.get_logger().info("Follower torque off verified.")
        if self.steps is not None:
            self.steps.close()


def main():
    stopping = False

    def request_stop(_signal, _frame):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
    init_ros()
    node = None
    try:
        node = Follower()
        while not stopping and rclpy.ok() and not node.finished:
            rclpy.spin_once(node, timeout_sec=0.1)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            try:
                node.close()
            finally:
                node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
