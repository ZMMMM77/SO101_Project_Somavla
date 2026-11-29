"""Configure and read an SO-101 leader on the follower's Feetech bus."""

import argparse
import math
from dataclasses import replace
from pathlib import Path

from lerobot.motors.feetech import FeetechMotorsBus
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


class SharedBusLeader:
    def __init__(self, port, cart, log):
        self.leader = make_leader(port)
        self.cart = cart
        self.log = log
        self.engaged = False
        self.blocked = False

    def attach(self, follower_bus):
        bus = self.leader.bus
        calibration = self.leader.calibration
        if set(calibration) != set(bus.motors) or any(
            calibration[name].id != motor.id
            or not 0 <= calibration[name].range_min < calibration[name].range_max <= 4095
            for name, motor in bus.motors.items()
        ):
            raise ValueError(f"Calibrate leader IDs 7–12 first: {self.leader.calibration_fpath}")
        check_ids(follower_bus, FOLLOWER_IDS | LEADER_IDS)
        # Attach only the reader. The follower owns the open serial port and all motion writes.
        bus.port_handler = follower_bus.port_handler
        bus.sync_reader = GroupSyncRead(bus.port_handler, bus.packet_handler, 0, 0)
        if not bus.is_calibrated:
            raise ValueError("Leader calibration on the bus does not match its file.")
        if any(bus.sync_read("Torque_Enable", normalize=False).values()):
            raise ValueError("Leader torque is enabled. Power-cycle the arms before retrying.")
        self.leader.get_action()
        self.log.info("Shared bus ready. Align the arms before holding RB.")

    def target(self, enabled, rb_held, measured_q, measured_g):
        if not rb_held:
            self.engaged = self.blocked = False
            return None
        if not enabled:
            self.blocked = self.blocked or self.engaged
            return None
        if self.blocked:
            return None
        try:
            positions = self.leader.get_action()
            angles = [float(positions[key]) for key in self.cart.ARM_OBSERVATION_KEYS]
            grip = float(positions[self.cart.GRIPPER_KEY])
            if not all(math.isfinite(angle) for angle in angles) or not 0.0 <= grip <= 100.0:
                raise ValueError("Invalid leader position")
        except (ConnectionError, OSError, KeyError, ValueError) as exc:
            self.blocked = True
            self.log.warning(f"Leader feedback unavailable. Holding follower. Release RB to retry. {exc}")
            return None

        joints = self.cart.lerobot_deg_to_model_rad(angles)
        if not self.engaged and (
            max(abs(joints - measured_q)) > math.radians(10) or abs(grip - measured_g) > 15
        ):
            self.blocked = True
            self.log.warning("Align the joints and grippers, then release and press RB again.")
            return None
        self.engaged = True
        return joints, grip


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
